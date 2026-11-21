(ns einsum.models.kokoro
  "Kokoro-82M TTS Inference Modules for `clj-einsum` (`:uop-cpu` & `:uop-webgpu`, M2).

   Implements the core StyleTTS2 + iSTFTNet building blocks with exact PyTorch parity:
   - `fold-weight-norm`: folds PyTorch `weight_norm` (`g * v / ||v||_2`) into static weights
   - `adain1d-ast`: StyleTTS2 `AdaIN1d` (`InstanceNorm1d` over time axis + `(1 + gamma) * norm(x) + beta`)
   - `run-bilstm!`: batched input projection + single compiled LSTM cell step (`[i, f, g, o]` gate order)
   - `sine-gen`: hn-NSF harmonic excitation from F0 pitch contour
   - `run-custom-istft!`: Kokoro `CustomSTFT` inverse (`n_fft=20, hop_length=5`) via `:conv-transpose1d`
     with precomputed `[22, 1, 20]` Hann-windowed DFT basis + squared-Hann overlap-add normalization
   - `pcm-f32->wav-bytes`: 24 kHz 16-bit PCM RIFF/WAVE encoder."
  (:require [einsum.core :as ein]
            [einsum.runtime.safetensors :as st]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.render :as render]
            [einsum.uop.schedule :as schedule])
  (:import [java.lang.foreign Arena MemorySegment ValueLayout]
           [java.nio ByteBuffer ByteOrder]))

;; ---------------------------------------------------------------------------
;; 1. Weight-Norm Folding (PyTorch `torch.nn.utils.weight_norm`)
;; ---------------------------------------------------------------------------

(defn fold-weight-norm
  "Folds PyTorch `weight_norm` parameters `weight_g` (`[C_out]`) and `weight_v`
   (`shape = [C_out, ...]`) into a single flat float-array `W = g * v / ||v||_2`."
  ^floats [^floats g ^floats v shape]
  (let [c-out (long (first shape))
        stride (long (reduce * 1 (rest shape)))
        out (float-array (* c-out stride))]
    (dotimes [co c-out]
      (let [base (* co stride)
            norm-sq (loop [i 0 s 0.0]
                      (if (>= i stride)
                        s
                        (let [x (double (aget v (+ base i)))]
                          (recur (inc i) (+ s (* x x))))))
            inv-norm (if (pos? norm-sq) (/ (double (aget g co)) (Math/sqrt norm-sq)) 0.0)]
        (dotimes [i stride]
          (aset out (+ base i) (float (* (double (aget v (+ base i))) inv-norm))))))
    out))

;; ---------------------------------------------------------------------------
;; 2. AdaIN1d (InstanceNorm1d over Time Axis + Style Affine Modulation)
;; ---------------------------------------------------------------------------

(defn adain1d-ast
  "Builds a pure Tensor-Logic / UOp AST for Kokoro/StyleTTS2 `AdaIN1d`:
   `Y[b, c, t] = (1 + G[b, c]) * InstanceNorm1d(X[b, c, t]) + B[b, c]`.
   Because `X` is laid out `[B, C, T]`, `:layer-norm` over the last axis `T`
   is mathematically identical to `InstanceNorm1d`."
  [out-kw x-kw g-kw b-kw {:keys [eps] :or {eps 1e-5}}]
  [:block {:name :adain1d}
   [:layer-norm [:normed :b :c :t] [x-kw :b :c :t] {:eps eps}]
   [:constant [:one] {:value 1.0 :type [:tensor [] :f32]}]
   [:+ [:scale :b :c] [g-kw :b :c] [:one]]
   [:= [:scaled :b :c :t] [:normed :b :c :t] [:scale :b :c]]
   [:= [out-kw :b :c :t] [:scaled :b :c :t]]
   [:= [out-kw :b :c :t] [b-kw :b :c]]])

;; ---------------------------------------------------------------------------
;; 3. Bidirectional LSTM (Exact PyTorch [i, f, g, o] Gate Order)
;; ---------------------------------------------------------------------------

(defn- add-bias-pair
  ^floats [^floats b-ih ^floats b-hh]
  (let [n (alength b-ih)
        out (float-array n)]
    (dotimes [i n]
      (aset out i (float (+ (double (aget b-ih i)) (double (aget b-hh i))))))
    out))

(defn- lstm-proj-ast
  "Batched input projection `P[t, g] = sum_d X[t, d] * W_ih[g, d] + B[g]`."
  []
  [:block {:name :lstm_proj}
   [:= [:P :t :g] [:X :t :d] [:W_ih :g :d]]
   [:= [:P_out :t :g] [:P :t :g]]
   [:= [:P_out :t :g] [:B :g]]])

(defn- lstm-cell-step-ast
  "Single-step LSTM cell AST with exact PyTorch `[i, f, g, o]` gate order.
   Inputs: `Pre_t [4H]`, `H_prev [H]`, `C_prev [H]`, `W_hh [4H, H]`.
   Outputs: `H_new [H]`, `C_new [H]`."
  [h]
  (let [h (long h)]
    [:block {:name :lstm_cell_step}
     [:= [:hh :g] [:W_hh :g :j] [:H_prev :j]]
     [:+ [:gates :g] [:Pre_t :g] [:hh :g]]
     [:slice [:i_raw :j] [:gates :g] {:starts [0] :limits [h] :shape [h]}]
     [:slice [:f_raw :j] [:gates :g] {:starts [h] :limits [(* 2 h)] :shape [h]}]
     [:slice [:g_raw :j] [:gates :g] {:starts [(* 2 h)] :limits [(* 3 h)] :shape [h]}]
     [:slice [:o_raw :j] [:gates :g] {:starts [(* 3 h)] :limits [(* 4 h)] :shape [h]}]
     [:sigmoid [:i_gate :j] [:i_raw :j]]
     [:sigmoid [:f_gate :j] [:f_raw :j]]
     [:tanh [:g_gate :j] [:g_raw :j]]
     [:sigmoid [:o_gate :j] [:o_raw :j]]
     [:* [:fc :j] [:f_gate :j] [:C_prev :j]]
     [:* [:ig :j] [:i_gate :j] [:g_gate :j]]
     [:+ [:C_new :j] [:fc :j] [:ig :j]]
     [:tanh [:tc :j] [:C_new :j]]
     [:* [:H_new :j] [:o_gate :j] [:tc :j]]]))

(defn- run-lstm-direction!
  [ctx {:keys [t in-dim hidden-dim]} {:keys [x w-ih w-hh b-ih b-hh]} reverse?]
  (let [t (long t)
        in-dim (long in-dim)
        h (long hidden-dim)
        h4 (* 4 h)
        bias-sum (add-bias-pair b-ih b-hh)
        proj-in [[:X [:tensor [t in-dim] :f32]]
                 [:W_ih [:tensor [h4 in-dim] :f32]]
                 [:B [:tensor [h4] :f32]]]
        cell-in [[:Pre_t [:tensor [h4] :f32]]
                 [:H_prev [:tensor [h] :f32]]
                 [:C_prev [:tensor [h] :f32]]
                 [:W_hh [:tensor [h4 h] :f32]]]
        out (float-array (* t h))]
    (with-open [k-proj (ein/compile-kernel ctx "lstm_proj" (lstm-proj-ast) {:in proj-in :out [:P_out]})
                k-cell (ein/compile-kernel ctx "lstm_cell" (lstm-cell-step-ast h) {:in cell-in :out [:H_new :C_new]})]
      (let [pre-all (ein/to-host-slice (k-proj [x w-ih bias-sum]) 0 (* t h4) (* t h4))
            steps (if reverse? (range (dec t) -1 -1) (range t))]
        (loop [rem-steps steps
               h-cur (float-array h)
               c-cur (float-array h)]
          (if (empty? rem-steps)
            out
            (let [step (long (first rem-steps))
                  pre-t (float-array h4)
                  _ (System/arraycopy pre-all (* step h4) pre-t 0 h4)
                  res (k-cell [pre-t h-cur c-cur w-hh])
                  h-buf (if (vector? res) (first res) (:H_new res))
                  c-buf (if (vector? res) (second res) (:C_new res))
                  h-next (ein/to-host-slice h-buf 0 h h)
                  c-next (ein/to-host-slice c-buf 0 h h)]
              (System/arraycopy h-next 0 out (* step h) h)
              (recur (rest rem-steps) h-next c-next))))))))

(defn run-bilstm!
  "Executes a Bidirectional LSTM on `ctx` (`:uop-cpu` / `:uop`) with exact PyTorch
   `[i, f, g, o]` gate ordering. Returns flat float-array of shape `[T, 2 * hidden-dim]`."
  ^floats [ctx {:keys [t in-dim hidden-dim]}
           {:keys [x w-ih-f w-hh-f b-ih-f b-hh-f w-ih-b w-hh-b b-ih-b b-hh-b]}]
  (let [t (long t)
        h (long hidden-dim)
        fwd (run-lstm-direction! ctx {:t t :in-dim in-dim :hidden-dim h}
                                 {:x x :w-ih w-ih-f :w-hh w-hh-f :b-ih b-ih-f :b-hh b-hh-f}
                                 false)
        bwd (run-lstm-direction! ctx {:t t :in-dim in-dim :hidden-dim h}
                                 {:x x :w-ih w-ih-b :w-hh w-hh-b :b-ih b-ih-b :b-hh b-hh-b}
                                 true)
        out (float-array (* t 2 h))]
    (dotimes [ti t]
      (System/arraycopy fwd (* ti h) out (* ti 2 h) h)
      (System/arraycopy bwd (* ti h) out (+ (* ti 2 h) h) h))
    out))

;; ---------------------------------------------------------------------------
;; 4. SineGen (hn-NSF Harmonic Excitation from F0 Contour)
;; ---------------------------------------------------------------------------

(defn sine-gen
  "Kokoro iSTFTNet `SineGen` harmonic source generator.
   Upsamples `f0` by `upsample-scale`, integrates phase via `cumsum`, and generates
   `(inc harmonic-num)` harmonic sine waves gated by `voiced-threshold`."
  [^floats f0 {:keys [sample-rate upsample-scale harmonic-num voiced-threshold sine-amp]
               :or {sample-rate 24000
                    upsample-scale 60
                    harmonic-num 8
                    voiced-threshold 10.0
                    sine-amp 0.1}}]
  (let [n-frames (alength f0)
        scale (long upsample-scale)
        n-samples (* n-frames scale)
        n-harm (inc (long harmonic-num))
        sr (double sample-rate)
        v-thresh (double voiced-threshold)
        amp (double sine-amp)
        ;; Nearest-neighbor upsample matching Kokoro's F0 upsampling + phase cumsum
        f0-up (double-array n-samples)
        uv (double-array n-samples)
        _ (dotimes [fi n-frames]
            (let [fv (double (aget f0 fi))
                  voiced (if (> fv v-thresh) 1.0 0.0)
                  base (* fi scale)]
              (dotimes [s scale]
                (aset f0-up (+ base s) fv)
                (aset uv (+ base s) voiced))))
        ;; Generate [n-harm, n-samples] harmonic sine waves
        waves (float-array (* n-harm n-samples))]
    (dotimes [h n-harm]
      (let [mult (double (inc h))
            row-base (* h n-samples)]
        (loop [t 0
               phase 0.0]
          (when (< t n-samples)
            (let [rad-inc (/ (* (aget f0-up t) mult) sr)
                  p-next (let [p (+ phase rad-inc)] (- p (Math/floor p)))
                  val (* (aget uv t) amp (Math/sin (* 2.0 Math/PI p-next)))]
              (aset waves (+ row-base t) (float val))
              (recur (inc t) p-next))))))
    {:samples n-samples
     :harmonics n-harm
     :sine-waves waves
     :uv uv}))

;; ---------------------------------------------------------------------------
;; 5. CustomSTFT Inverse (n_fft=20, hop_length=5 via :conv-transpose1d) + WAV
;; ---------------------------------------------------------------------------

(defn hann-window
  "Periodic Hann window of length `n`."
  ^doubles [n]
  (let [n (long n)
        w (double-array n)]
    (dotimes [i n]
      (aset w i (* 0.5 (- 1.0 (Math/cos (/ (* 2.0 Math/PI (double i)) (double n)))))))
    w))

(defn custom-istft-basis
  "Precomputes Kokoro `CustomSTFT` inverse DFT basis `[2 * n_bins, 1, n_fft]`
   (cosine + sine kernels multiplied by the periodic Hann window)."
  ^floats [n-fft]
  (let [n-fft (long n-fft)
        n-bins (inc (quot n-fft 2))
        win (hann-window n-fft)
        basis (float-array (* 2 n-bins n-fft))
        inv-n (/ 1.0 (double n-fft))]
    (dotimes [k n-bins]
      (let [scale (if (or (zero? k) (= k (quot n-fft 2))) inv-n (* 2.0 inv-n))
            cos-base (* k n-fft)
            sin-base (* (+ n-bins k) n-fft)]
        (dotimes [n n-fft]
          (let [angle (/ (* 2.0 Math/PI (double k) (double n)) (double n-fft))
                w (aget win n)]
            (aset basis (+ cos-base n) (float (* scale w (Math/cos angle))))
            (aset basis (+ sin-base n) (float (* -1.0 scale w (Math/sin angle))))))))
    basis))

(defn run-custom-istft!
  "Executes Kokoro's `CustomSTFT` inverse transform (`n_fft=20, hop_length=5`) using
   compiled `:conv-transpose1d` on `ctx` + squared-Hann overlap-add normalization.
   `mag` & `phase`: flat float-arrays of shape `[n_bins, frames]`."
  ^floats [ctx ^floats mag ^floats phase {:keys [frames n-fft hop-length]
                                          :or {n-fft 20 hop-length 5}}]
  (let [frames (long frames)
        n-fft (long n-fft)
        hop (long hop-length)
        n-bins (inc (quot n-fft 2))
        pad (quot n-fft 2)
        spec (float-array (* 2 n-bins frames))
        _ (dotimes [k n-bins]
            (dotimes [f frames]
              (let [idx (+ (* k frames) f)
                    m (double (aget mag idx))
                    p (double (aget phase idx))]
                (aset spec idx (float (* m (Math/cos p))))
                (aset spec (+ (* (+ n-bins k) frames) f) (float (* m (Math/sin p)))))))
        basis (custom-istft-basis n-fft)
        out-len (+ (* (dec frames) hop) (- (* 2 pad)) n-fft)
        ast [:steps
             [:conv-transpose1d [:Wave :b :c :t] [:Spec :b :ci :f] [:Basis :ci :c :k]
              {:stride hop :padding pad :output-padding 0 :dilation 1 :groups 1}]]
        in-spec [[:Spec [:tensor [1 (* 2 n-bins) frames] :f32]]
                 [:Basis [:tensor [(* 2 n-bins) 1 n-fft] :f32]]]
        raw-wave (with-open [kern (ein/compile-kernel ctx "kokoro_custom_istft" ast {:in in-spec :out [:Wave]})]
                   (ein/to-host-slice (kern [spec basis]) 0 out-len out-len))
        ;; Overlap-add squared-Hann window normalization
        win (hann-window n-fft)
        win-sum (double-array out-len)
        _ (dotimes [f frames]
            (dotimes [k n-fft]
              (let [t (- (+ (* f hop) k) pad)]
                (when (and (>= t 0) (< t out-len))
                  (let [w (aget win k)]
                    (aset win-sum t (+ (aget win-sum t) (* w w))))))))
        norm-wave (float-array out-len)]
    (dotimes [t out-len]
      (let [denom (max 1e-8 (aget win-sum t))]
        (aset norm-wave t (float (/ (double (aget raw-wave t)) denom)))))
    norm-wave))

(defn pcm-f32->wav-bytes
  "Encodes a mono float32 PCM waveform in `[-1.0, 1.0]` into a standard 16-bit
   little-endian RIFF/WAVE byte array at `sample-rate` Hz (24000 for Kokoro-82M)."
  ^bytes [^floats pcm sample-rate]
  (let [n (alength pcm)
        sr (int sample-rate)
        data-bytes (* n 2)
        bb (-> (ByteBuffer/allocate (+ 44 data-bytes))
               (.order ByteOrder/LITTLE_ENDIAN))]
    (.put bb (.getBytes "RIFF" "US-ASCII"))
    (.putInt bb (+ 36 data-bytes))
    (.put bb (.getBytes "WAVE" "US-ASCII"))
    (.put bb (.getBytes "fmt " "US-ASCII"))
    (.putInt bb 16)
    (.putShort bb (short 1)) ;; PCM
    (.putShort bb (short 1)) ;; Mono
    (.putInt bb sr)
    (.putInt bb (* sr 2))
    (.putShort bb (short 2))
    (.putShort bb (short 16))
    (.put bb (.getBytes "data" "US-ASCII"))
    (.putInt bb data-bytes)
    (dotimes [i n]
      (let [clamped (max -1.0 (min 1.0 (double (aget pcm i))))
            s16 (short (Math/round (* clamped 32767.0)))]
        (.putShort bb s16)))
    (.array bb)))

;; ---------------------------------------------------------------------------
;; 6. M2b: Zero-Copy Safetensors Loading & Real Kokoro-82M Config
;; ---------------------------------------------------------------------------

(def kokoro-v1-config
  "Exact architecture constants from `hexgrad/Kokoro-82M` `config.json`."
  {:n-token 178
   :hidden-dim 512
   :style-dim 128
   :text-encoder-kernel-size 5
   :upsample-rates [10 6]
   :upsample-kernel-sizes [20 12]
   :resblock-kernel-sizes [3 7 11]
   :resblock-dilation-sizes [[1 3 5] [1 3 5] [1 3 5]]
   :n-fft 20
   :hop-length 5
   :sample-rate 24000})

(defn read-safetensors-f32
  "Reads selected `tensor-names` (or all F32 tensors if `tensor-names` is nil) from a
   `.safetensors` file via Panama FFM zero-copy mmap. Returns `{name {:shape [...] :data float-array}}`."
  ([file-path]
   (read-safetensors-f32 file-path nil))
  ([file-path tensor-names]
   (with-open [arena (Arena/ofConfined)]
     (let [mapped (st/map-safetensors-weights file-path arena)
           hdr (:header mapped)
           keys-to-load (if tensor-names
                          (vec tensor-names)
                          (vec (remove #(= "__metadata__" %) (keys hdr))))]
       (into {}
             (for [k keys-to-load
                   :let [info (get hdr k)]
                   :when (and info (= "F32" (get info "dtype")))]
               (let [sh (mapv long (get info "shape"))
                     ^MemorySegment seg (st/get-tensor-slice mapped k)
                     n (long (reduce * 1 sh))
                     arr (float-array n)]
                 (dotimes [i n]
                   (aset arr i (.get seg ValueLayout/JAVA_FLOAT_UNALIGNED (* 4 (long i)))))
                 [k {:shape sh :data arr}])))))))

;; ---------------------------------------------------------------------------
;; 7. M3: Bucketed :uop-webgpu Compilation (L_frames in {128, 256, 512, 1024})
;; ---------------------------------------------------------------------------

(def ^:const FRAME-BUCKETS
  "Fixed L_frames buckets eliminating dynamic WGSL shader recompilation in browser WebGPU."
  [128 256 512 1024])

(defn select-frame-bucket
  "Returns the smallest fixed `L_frames` bucket `>= n-frames` from `FRAME-BUCKETS`,
   or `nil` if `n-frames > 1024` (requiring sentence chunking)."
  [n-frames]
  (let [n (long n-frames)]
    (some #(when (>= (long %) n) (long %)) FRAME-BUCKETS)))

(defn pad-frames-to-bucket
  "Zero-pads a `[C, L_frames]` flat float-array along the time axis to `[C, bucket-frames]`."
  ^floats [^floats data c l-frames bucket-frames]
  (let [c (long c)
        l (long l-frames)
        b (long bucket-frames)
        out (float-array (* c b))]
    (dotimes [ci c]
      (System/arraycopy data (* ci l) out (* ci b) l))
    out))

(defn istft-output-length
  "Exact output PCM sample count for `frames` spectrogram frames (`n_fft=20, hop=5`)."
  [frames {:keys [n-fft hop-length] :or {n-fft 20 hop-length 5}}]
  (let [pad (quot (long n-fft) 2)]
    (+ (* (dec (long frames)) (long hop-length)) (- (* 2 pad)) (long n-fft))))

(defn trim-waveform-from-bucket
  "Trims a bucket-padded 24 kHz waveform back to the exact sample count for `orig-frames`."
  ^floats [^floats padded-wave orig-frames opts]
  (let [exact-len (min (alength padded-wave) (long (istft-output-length orig-frames opts)))
        out (float-array exact-len)]
    (System/arraycopy padded-wave 0 out 0 exact-len)
    out))

(defn compile-kokoro-webgpu-buckets
  "Pre-compiles the 4 fixed-size `L_frames` (`128, 256, 512, 1024`) `:uop-webgpu` WGSL
   shader bundles for Kokoro-82M's `CustomSTFT` inverse (`ConvTranspose1d`, `c_in=22, c_out=1, k=20, stride=5`)."
  []
  (let [n-fft 20
        hop 5
        pad (quot n-fft 2)
        c-in 22]
    {:engine "clj-einsum:uop-webgpu"
     :model "Kokoro-82M"
     :n-fft n-fft
     :hop-length hop
     :buckets
     (into (sorted-map)
           (for [b FRAME-BUCKETS]
             (let [in-spec [[:Spec [:tensor [1 c-in b] :f32]]
                            [:Basis [:tensor [c-in 1 n-fft] :f32]]]
                   ast [:steps
                        [:conv-transpose1d [:Wave :b :c :t] [:Spec :b :ci :f] [:Basis :ci :c :k]
                         {:stride hop :padding pad :output-padding 0 :dilation 1 :groups 1}]]
                   uop-graph (uop-lower/ast->uop-graph (str "kokoro_istft_b" b) in-spec ast [:Wave])
                   sched (schedule/schedule-graph uop-graph)
                   k0 (first (:kernels sched))
                   wgsl (render/render-wgsl (opt/optimize-kernel k0 {:target :rocm}))]
               [b {:l-frames b
                   :out-samples (istft-output-length b {:n-fft n-fft :hop-length hop})
                   :target (:target wgsl)
                   :entry-point (:entry-point wgsl)
                   :workgroup-size (:workgroup-size wgsl)
                   :grid (:grid wgsl)
                   :source-bytes (count (.getBytes ^String (:source wgsl) "UTF-8"))
                   :source (:source wgsl)}])))}))
