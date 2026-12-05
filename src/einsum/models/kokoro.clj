(ns einsum.models.kokoro
  "Kokoro-82M TTS Inference Engine for `clj-einsum` (`:uop-cpu` & `:uop-webgpu`, M2–M4).

   Implements the full 459-tensor Kokoro-82M v1.0 StyleTTS2 + iSTFTNet pipeline with
   exact PyTorch `KModel` parity:
   - `fold-weight-norm`: folds PyTorch `weight_norm` (`g * v / ||v||_2`) into static weights
   - `adain1d-ast`: StyleTTS2 `AdaIN1d` (`InstanceNorm1d` over time axis + `(1 + gamma) * norm(x) + beta`)
   - `run-bilstm!`: batched input projection + compiled LSTM cell step (`[i, f, g, o]` gate order)
   - `sine-gen`: hn-NSF harmonic excitation from F0 pitch contour
   - `run-custom-istft!`: Kokoro `CustomSTFT` inverse (`n_fft=20, hop_length=5`) via `:conv-transpose1d`
     with precomputed `[22, 1, 20]` Hann-windowed DFT basis + squared-Hann overlap-add normalization
   - `pcm-f32->wav-bytes`: 24 kHz 16-bit PCM RIFF/WAVE encoder
   - Full M4b end-to-end graph: CustomALBERT -> ProsodyPredictor -> TextEncoder -> Decoder/iSTFTNet
   - High-level API: `load-kokoro-weights!`, `load-voice-pack!`, `synthesize-speech!`."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [einsum.core :as ein]
            [einsum.models.kokoro-phonemizer :as phonemizer]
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

;; ---------------------------------------------------------------------------
;; 8. M4b: Full 459-Tensor Kokoro-82M End-to-End Inference Graph (:uop-cpu)
;; ---------------------------------------------------------------------------

(defn- w-data
  ^floats [weights ^String k]
  (let [entry (get weights k)]
    (when-not entry
      (throw (ex-info (str "Missing Kokoro weight tensor: " k) {:key k})))
    (:data entry)))

(defn- get-cached-kernel!
  [ctx cache cache-key name-str ast spec]
  (if-let [k (get @cache cache-key)]
    k
    (let [k (ein/compile-kernel ctx name-str ast spec)]
      (swap! cache assoc cache-key k)
      k)))

(defn- close-kernel-cache!
  [cache]
  (doseq [k (vals @cache)]
    (try (.close ^java.lang.AutoCloseable k) (catch Exception _ nil)))
  (reset! cache {}))

(defn- run-conv1d!
  ^floats [ctx cache ^floats x c-in t-in ^floats w c-out k ^floats b
           {:keys [stride padding dilation groups]
            :or {stride 1 padding 0 dilation 1 groups 1}}]
  (let [c-in (long c-in)
        t-in (long t-in)
        c-out (long c-out)
        k (long k)
        stride (long stride)
        padding (long padding)
        dilation (long dilation)
        groups (long groups)
        c-in-g (quot c-in groups)
        t-out (inc (quot (- (+ t-in (* 2 padding)) (* dilation (dec k)) 1) stride))
        has-bias? (some? b)
        cache-key [:conv1d c-in t-in c-out c-in-g k stride padding dilation groups has-bias?]
        ast (if has-bias?
              [:steps [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :cig :k] [:B :co]
                       {:stride stride :padding padding :dilation dilation :groups groups}]]
              [:steps [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :cig :k]
                       {:stride stride :padding padding :dilation dilation :groups groups}]])
        in-spec (if has-bias?
                  [[:X [:tensor [1 c-in t-in] :f32]]
                   [:W [:tensor [c-out c-in-g k] :f32]]
                   [:B [:tensor [c-out] :f32]]]
                  [[:X [:tensor [1 c-in t-in] :f32]]
                   [:W [:tensor [c-out c-in-g k] :f32]]])
        kern (get-cached-kernel! ctx cache cache-key
                                 (str "k_c1d_" c-in "_" c-out "_" k "_" t-in "_" stride "_" dilation "_" groups)
                                 ast {:in in-spec :out [:Y]})
        out-n (* c-out t-out)
        args (if has-bias? [x w b] [x w])]
    (ein/to-host-slice (kern args) 0 out-n out-n)))

(defn- run-conv-transpose1d!
  ^floats [ctx cache ^floats x c-in t-in ^floats w c-out k ^floats b
           {:keys [stride padding output-padding dilation groups]
            :or {stride 1 padding 0 output-padding 0 dilation 1 groups 1}}]
  (let [c-in (long c-in)
        t-in (long t-in)
        c-out (long c-out)
        k (long k)
        stride (long stride)
        padding (long padding)
        out-pad (long output-padding)
        dilation (long dilation)
        groups (long groups)
        c-out-g (quot c-out groups)
        t-out (+ (* (dec t-in) stride) (- (* 2 padding)) (* dilation (dec k)) out-pad 1)
        has-bias? (some? b)
        cache-key [:convt1d c-in t-in c-out c-out-g k stride padding out-pad dilation groups has-bias?]
        ast (if has-bias?
              [:steps [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :cog :k] [:B :co]
                       {:stride stride :padding padding :output-padding out-pad :dilation dilation :groups groups}]]
              [:steps [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :cog :k]
                       {:stride stride :padding padding :output-padding out-pad :dilation dilation :groups groups}]])
        in-spec (if has-bias?
                  [[:X [:tensor [1 c-in t-in] :f32]]
                   [:W [:tensor [c-in c-out-g k] :f32]]
                   [:B [:tensor [c-out] :f32]]]
                  [[:X [:tensor [1 c-in t-in] :f32]]
                   [:W [:tensor [c-in c-out-g k] :f32]]])
        kern (get-cached-kernel! ctx cache cache-key
                                 (str "k_ct1d_" c-in "_" c-out "_" k "_" t-in "_" stride "_" groups)
                                 ast {:in in-spec :out [:Y]})
        out-n (* c-out t-out)
        args (if has-bias? [x w b] [x w])]
    (ein/to-host-slice (kern args) 0 out-n out-n)))

(defn- run-linear!
  "Batched linear projection `Y[t, o] = sum_i X[t, i] * W[o, i] + B[o]` on `:uop-cpu`."
  ^floats [ctx cache ^floats x t in-dim ^floats w out-dim ^floats b]
  (let [t (long t)
        in-dim (long in-dim)
        out-dim (long out-dim)
        cache-key [:linear t in-dim out-dim]
        ast [:block {:name :linear}
             [:= [:P :t :o] [:X :t :i] [:W :o :i]]
             [:= [:Y :t :o] [:P :t :o]]
             [:= [:Y :t :o] [:B :o]]]
        in-spec [[:X [:tensor [t in-dim] :f32]]
                 [:W [:tensor [out-dim in-dim] :f32]]
                 [:B [:tensor [out-dim] :f32]]]
        kern (get-cached-kernel! ctx cache cache-key
                                 (str "k_lin_" t "_" in-dim "_" out-dim)
                                 ast {:in in-spec :out [:Y]})
        out-n (* t out-dim)]
    (ein/to-host-slice (kern [x w b]) 0 out-n out-n)))

(defn- run-linear-1d
  "Single-vector linear `Y[o] = sum_i X[i] * W[o, i] + B[o]` (used for style `fc` projections)."
  ^floats [^floats x in-dim ^floats w out-dim ^floats b]
  (let [in-dim (long in-dim)
        out-dim (long out-dim)
        out (float-array out-dim)]
    (dotimes [o out-dim]
      (let [base (* o in-dim)]
        (loop [i 0 acc (double (aget b o))]
          (if (>= i in-dim)
            (aset out o (float acc))
            (recur (inc i) (+ acc (* (double (aget x i)) (double (aget w (+ base i))))))))))
    out))

(defn- run-lstm-dir-cached!
  ^floats [ctx cache t in-dim h ^floats x ^floats w-ih ^floats w-hh ^floats b-ih ^floats b-hh reverse?]
  (let [t (long t)
        in-dim (long in-dim)
        h (long h)
        h4 (* 4 h)
        bias-sum (add-bias-pair b-ih b-hh)
        k-proj (get-cached-kernel! ctx cache [:lstm-proj t in-dim h4]
                                   (str "k_lproj_" t "_" in-dim "_" h4)
                                   (lstm-proj-ast)
                                   {:in [[:X [:tensor [t in-dim] :f32]]
                                         [:W_ih [:tensor [h4 in-dim] :f32]]
                                         [:B [:tensor [h4] :f32]]]
                                    :out [:P_out]})
        k-cell (get-cached-kernel! ctx cache [:lstm-cell h]
                                   (str "k_lcell_" h)
                                   (lstm-cell-step-ast h)
                                   {:in [[:Pre_t [:tensor [h4] :f32]]
                                         [:H_prev [:tensor [h] :f32]]
                                         [:C_prev [:tensor [h] :f32]]
                                         [:W_hh [:tensor [h4 h] :f32]]]
                                    :out [:H_new :C_new]})
        pre-all (ein/to-host-slice (k-proj [x w-ih bias-sum]) 0 (* t h4) (* t h4))
        out (float-array (* t h))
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
          (recur (rest rem-steps) h-next c-next))))))

(defn- run-bilstm-by-prefix!
  ^floats [ctx cache weights ^String prefix t in-dim h ^floats x]
  (let [t (long t)
        h (long h)
        fwd (run-lstm-dir-cached! ctx cache t in-dim h x
                                  (w-data weights (str prefix ".weight_ih_l0"))
                                  (w-data weights (str prefix ".weight_hh_l0"))
                                  (w-data weights (str prefix ".bias_ih_l0"))
                                  (w-data weights (str prefix ".bias_hh_l0"))
                                  false)
        bwd (run-lstm-dir-cached! ctx cache t in-dim h x
                                  (w-data weights (str prefix ".weight_ih_l0_reverse"))
                                  (w-data weights (str prefix ".weight_hh_l0_reverse"))
                                  (w-data weights (str prefix ".bias_ih_l0_reverse"))
                                  (w-data weights (str prefix ".bias_hh_l0_reverse"))
                                  true)
        out (float-array (* t 2 h))]
    (dotimes [ti t]
      (System/arraycopy fwd (* ti h) out (* ti 2 h) h)
      (System/arraycopy bwd (* ti h) out (+ (* ti 2 h) h) h))
    out))

;; Pure float-array tensor helpers

(defn- transpose-2d
  "Transposes a flat `[R, C]` float-array to `[C, R]`."
  ^floats [^floats x r c]
  (let [r (long r)
        c (long c)
        out (float-array (* r c))]
    (dotimes [ri r]
      (let [r-base (* ri c)]
        (dotimes [ci c]
          (aset out (+ (* ci r) ri) (aget x (+ r-base ci))))))
    out))

(defn- add-arrays
  ^floats [^floats a ^floats b]
  (let [n (alength a)
        out (float-array n)]
    (dotimes [i n]
      (aset out i (float (+ (double (aget a i)) (double (aget b i))))))
    out))

(defn- layer-norm-last-axis
  "LayerNorm over the last axis `D` of `[N, D]` with optional `gamma`, `beta`, and `eps`."
  ^floats [^floats x n d ^floats gamma ^floats beta eps]
  (let [n (long n)
        d (long d)
        eps (double eps)
        out (float-array (* n d))]
    (dotimes [i n]
      (let [base (* i d)
            mean (/ (loop [j 0 s 0.0]
                      (if (>= j d) s (recur (inc j) (+ s (double (aget x (+ base j)))))))
                    (double d))
            var (/ (loop [j 0 s 0.0]
                     (if (>= j d)
                       s
                       (let [diff (- (double (aget x (+ base j))) mean)]
                         (recur (inc j) (+ s (* diff diff))))))
                   (double d))
            inv-std (/ 1.0 (Math/sqrt (+ var eps)))]
        (dotimes [j d]
          (let [normed (* (- (double (aget x (+ base j))) mean) inv-std)
                v (if gamma
                    (+ (* (double (aget gamma j)) normed) (double (aget beta j)))
                    normed)]
            (aset out (+ base j) (float v))))))
    out))

(defn- channel-layer-norm
  "Kokoro `modules.LayerNorm`: LayerNorm across `C` channels at each timestep `t` for `[C, T]`."
  ^floats [^floats x c t ^floats gamma ^floats beta eps]
  (let [c (long c)
        t (long t)
        eps (double eps)
        out (float-array (* c t))]
    (dotimes [ti t]
      (let [mean (/ (loop [ci 0 s 0.0]
                      (if (>= ci c) s (recur (inc ci) (+ s (double (aget x (+ (* ci t) ti)))))))
                    (double c))
            var (/ (loop [ci 0 s 0.0]
                     (if (>= ci c)
                       s
                       (let [diff (- (double (aget x (+ (* ci t) ti))) mean)]
                         (recur (inc ci) (+ s (* diff diff))))))
                   (double c))
            inv-std (/ 1.0 (Math/sqrt (+ var eps)))]
        (dotimes [ci c]
          (let [idx (+ (* ci t) ti)
                normed (* (- (double (aget x idx)) mean) inv-std)
                v (+ (* (double (aget gamma ci)) normed) (double (aget beta ci)))]
            (aset out idx (float v))))))
    out))

(defn- ada-layer-norm-tc
  "Kokoro `AdaLayerNorm` on `[T, C]` with style `s [128]` and `fc [2C, 128]`."
  ^floats [^floats x t c ^floats s ^floats fc-w ^floats fc-b]
  (let [t (long t)
        c (long c)
        h (run-linear-1d s 128 fc-w (* 2 c) fc-b)
        out (float-array (* t c))]
    (dotimes [ti t]
      (let [base (* ti c)
            mean (/ (loop [ci 0 acc 0.0]
                      (if (>= ci c) acc (recur (inc ci) (+ acc (double (aget x (+ base ci)))))))
                    (double c))
            var (/ (loop [ci 0 acc 0.0]
                     (if (>= ci c)
                       acc
                       (let [diff (- (double (aget x (+ base ci))) mean)]
                         (recur (inc ci) (+ acc (* diff diff))))))
                   (double c))
            inv-std (/ 1.0 (Math/sqrt (+ var 1e-5)))]
        (dotimes [ci c]
          (let [normed (* (- (double (aget x (+ base ci))) mean) inv-std)
                g (+ 1.0 (double (aget h ci)))
                bt (double (aget h (+ c ci)))]
            (aset out (+ base ci) (float (+ (* g normed) bt)))))))
    out))

(defn- adain1d-ct
  "Kokoro `AdaIN1d` on `[C, T]` with style `s [128]` and `fc [2C, 128]`."
  ^floats [^floats x c t ^floats s ^floats fc-w ^floats fc-b]
  (let [c (long c)
        t (long t)
        h (run-linear-1d s 128 fc-w (* 2 c) fc-b)
        out (float-array (* c t))]
    (dotimes [ci c]
      (let [base (* ci t)
            mean (/ (loop [ti 0 acc 0.0]
                      (if (>= ti t) acc (recur (inc ti) (+ acc (double (aget x (+ base ti)))))))
                    (double t))
            var (/ (loop [ti 0 acc 0.0]
                     (if (>= ti t)
                       acc
                       (let [diff (- (double (aget x (+ base ti))) mean)]
                         (recur (inc ti) (+ acc (* diff diff))))))
                   (double t))
            inv-std (/ 1.0 (Math/sqrt (+ var 1e-5)))
            g (+ 1.0 (double (aget h ci)))
            bt (double (aget h (+ c ci)))]
        (dotimes [ti t]
          (let [normed (* (- (double (aget x (+ base ti))) mean) inv-std)]
            (aset out (+ base ti) (float (+ (* g normed) bt)))))))
    out))

(defn- leaky-relu-arr
  ^floats [^floats x ^double slope]
  (let [n (alength x)
        out (float-array n)]
    (dotimes [i n]
      (let [v (double (aget x i))]
        (aset out i (float (if (>= v 0.0) v (* slope v))))))
    out))

(defn- snake1d-arr
  "Snake1D activation: `x + (1 / alpha) * sin(alpha * x)^2` on `[C, T]` with `alpha [C]`."
  ^floats [^floats x c t ^floats alpha]
  (let [c (long c)
        t (long t)
        out (float-array (* c t))]
    (dotimes [ci c]
      (let [base (* ci t)
            a (double (aget alpha ci))
            inv-a (/ 1.0 a)]
        (dotimes [ti t]
          (let [v (double (aget x (+ base ti)))
                s (Math/sin (* a v))]
            (aset out (+ base ti) (float (+ v (* inv-a s s))))))))
    out))

(defn- gelu-new-arr
  "HuggingFace ALBERT `NewGELUActivation`: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`."
  ^floats [^floats x]
  (let [n (alength x)
        c (Math/sqrt (/ 2.0 Math/PI))
        out (float-array n)]
    (dotimes [i n]
      (let [v (double (aget x i))
            inner (* c (+ v (* 0.044715 v v v)))]
        (aset out i (float (* 0.5 v (+ 1.0 (Math/tanh inner)))))))
    out))

(defn- cat-channels
  "Concatenates `[C_i, T]` float-arrays along the channel axis."
  ^floats [arrs]
  (let [total (long (reduce + 0 (map #(alength ^floats %) arrs)))
        out (float-array total)]
    (loop [rem arrs
           off 0]
      (if (empty? rem)
        out
        (let [^floats a (first rem)
              len (alength a)]
          (System/arraycopy a 0 out off len)
          (recur (rest rem) (+ off len)))))))

(defn- cat-style-tc
  "Appends style `s [128]` to every timestep of `[T, C]` -> `[T, C + 128]`."
  ^floats [^floats x t c ^floats s]
  (let [t (long t)
        c (long c)
        sc (alength s)
        out-c (+ c sc)
        out (float-array (* t out-c))]
    (dotimes [ti t]
      (System/arraycopy x (* ti c) out (* ti out-c) c)
      (System/arraycopy s 0 out (+ (* ti out-c) c) sc))
    out))

(defn- upsample-nearest-2x
  "Nearest-neighbor 2x upsample along time axis of `[C, T]` -> `[C, 2*T]`."
  ^floats [^floats x c t]
  (let [c (long c)
        t (long t)
        t2 (* 2 t)
        out (float-array (* c t2))]
    (dotimes [ci c]
      (let [in-base (* ci t)
            out-base (* ci t2)]
        (dotimes [ti t]
          (let [v (aget x (+ in-base ti))]
            (aset out (+ out-base (* 2 ti)) v)
            (aset out (+ out-base (* 2 ti) 1) v)))))
    out))

(defn- reflection-pad-left-1
  "PyTorch `ReflectionPad1d((1, 0))` on `[C, T]` -> `[C, T + 1]`."
  ^floats [^floats x c t]
  (let [c (long c)
        t (long t)
        t1 (inc t)
        out (float-array (* c t1))]
    (dotimes [ci c]
      (let [in-base (* ci t)
            out-base (* ci t1)]
        (aset out out-base (aget x (+ in-base 1)))
        (System/arraycopy x in-base out (inc out-base) t)))
    out))

;; Stage 1: CustomALBERT + bert_encoder

(defn- multi-head-self-attention
  "Multi-head self-attention for ALBERT (`num_heads=12`, `head_dim=64`) on `Q, K, V [T, 768]`."
  ^floats [^floats q ^floats k ^floats v t num-heads head-dim]
  (let [t (long t)
        nh (long num-heads)
        hd (long head-dim)
        d (* nh hd)
        scale (/ 1.0 (Math/sqrt (double hd)))
        out (float-array (* t d))
        scores (double-array t)]
    (dotimes [h nh]
      (let [h-off (* h hd)]
        (dotimes [i t]
          (let [qi-base (+ (* i d) h-off)
                max-s (loop [j 0 mx Double/NEGATIVE_INFINITY]
                        (if (>= j t)
                          mx
                          (let [kj-base (+ (* j d) h-off)
                                dot (loop [m 0 acc 0.0]
                                      (if (>= m hd)
                                        (* acc scale)
                                        (recur (inc m)
                                               (+ acc (* (double (aget q (+ qi-base m)))
                                                         (double (aget k (+ kj-base m))))))))]
                            (aset scores j dot)
                            (recur (inc j) (max mx dot)))))
                sum-e (loop [j 0 se 0.0]
                        (if (>= j t)
                          se
                          (let [e (Math/exp (- (aget scores j) max-s))]
                            (aset scores j e)
                            (recur (inc j) (+ se e)))))
                inv-se (/ 1.0 sum-e)]
            (dotimes [m hd]
              (let [acc (loop [j 0 s 0.0]
                          (if (>= j t)
                            s
                            (let [w (* (aget scores j) inv-se)
                                  vj (double (aget v (+ (* j d) h-off m)))]
                              (recur (inc j) (+ s (* w vj))))))]
                (aset out (+ qi-base m) (float acc))))))))
    out))

(defn- run-albert!
  "Stage 1: CustomALBERT (12 shared-weight layers) + `bert_encoder`."
  [ctx cache weights input-ids]
  (let [t (count input-ids)
        emb-dim 128
        hid-dim 768
        inter-dim 2048
        w-emb (w-data weights "bert.embeddings.word_embeddings.weight")
        p-emb (w-data weights "bert.embeddings.position_embeddings.weight")
        t-emb (w-data weights "bert.embeddings.token_type_embeddings.weight")
        emb-sum (float-array (* t emb-dim))
        _ (dotimes [ti t]
            (let [tok (long (nth input-ids ti))
                  w-base (* tok emb-dim)
                  p-base (* ti emb-dim)
                  o-base (* ti emb-dim)]
              (dotimes [j emb-dim]
                (aset emb-sum (+ o-base j)
                      (float (+ (double (aget w-emb (+ w-base j)))
                                (double (aget p-emb (+ p-base j)))
                                (double (aget t-emb j))))))))
        emb-norm (layer-norm-last-axis
                  emb-sum t emb-dim
                  (w-data weights "bert.embeddings.LayerNorm.weight")
                  (w-data weights "bert.embeddings.LayerNorm.bias")
                  1e-12)
        x0 (run-linear! ctx cache emb-norm t emb-dim
                        (w-data weights "bert.encoder.embedding_hidden_mapping_in.weight")
                        hid-dim
                        (w-data weights "bert.encoder.embedding_hidden_mapping_in.bias"))
        pfx "bert.encoder.albert_layer_groups.0.albert_layers.0."
        q-w (w-data weights (str pfx "attention.query.weight"))
        q-b (w-data weights (str pfx "attention.query.bias"))
        k-w (w-data weights (str pfx "attention.key.weight"))
        k-b (w-data weights (str pfx "attention.key.bias"))
        v-w (w-data weights (str pfx "attention.value.weight"))
        v-b (w-data weights (str pfx "attention.value.bias"))
        d-w (w-data weights (str pfx "attention.dense.weight"))
        d-b (w-data weights (str pfx "attention.dense.bias"))
        aln-w (w-data weights (str pfx "attention.LayerNorm.weight"))
        aln-b (w-data weights (str pfx "attention.LayerNorm.bias"))
        ffn-w (w-data weights (str pfx "ffn.weight"))
        ffn-b (w-data weights (str pfx "ffn.bias"))
        ffno-w (w-data weights (str pfx "ffn_output.weight"))
        ffno-b (w-data weights (str pfx "ffn_output.bias"))
        fln-w (w-data weights (str pfx "full_layer_layer_norm.weight"))
        fln-b (w-data weights (str pfx "full_layer_layer_norm.bias"))
        bert-dur (loop [layer 0
                        x x0]
                   (if (>= layer 12)
                     x
                     (let [q (run-linear! ctx cache x t hid-dim q-w hid-dim q-b)
                           k (run-linear! ctx cache x t hid-dim k-w hid-dim k-b)
                           v (run-linear! ctx cache x t hid-dim v-w hid-dim v-b)
                           attn-ctx (multi-head-self-attention q k v t 12 64)
                           attn-proj (run-linear! ctx cache attn-ctx t hid-dim d-w hid-dim d-b)
                           x1 (layer-norm-last-axis (add-arrays x attn-proj) t hid-dim aln-w aln-b 1e-12)
                           ffn-h (gelu-new-arr (run-linear! ctx cache x1 t hid-dim ffn-w inter-dim ffn-b))
                           ffn-o (run-linear! ctx cache ffn-h t inter-dim ffno-w hid-dim ffno-b)
                           x2 (layer-norm-last-axis (add-arrays x1 ffn-o) t hid-dim fln-w fln-b 1e-12)]
                       (recur (inc layer) x2))))
        d-en-tc (run-linear! ctx cache bert-dur t hid-dim
                             (w-data weights "bert_encoder.weight")
                             512
                             (w-data weights "bert_encoder.bias"))
        d-en (transpose-2d d-en-tc t 512)]
    {:bert-dur bert-dur
     :d-en d-en}))

;; Shared AdainResBlk1d (used in ProsodyPredictor F0/N and Decoder encode/decode)

(defn- run-adain-resblk1d!
  ^floats [ctx cache weights ^String prefix ^floats x c-in c-out t ^floats s upsample?]
  (let [c-in (long c-in)
        c-out (long c-out)
        t (long t)
        t-out (if upsample? (* 2 t) t)
        learned-sc? (not= c-in c-out)
        ;; Residual branch
        r1 (adain1d-ct x c-in t s
                       (w-data weights (str prefix ".norm1.fc.weight"))
                       (w-data weights (str prefix ".norm1.fc.bias")))
        r2 (leaky-relu-arr r1 0.2)
        r3 (if upsample?
             (run-conv-transpose1d! ctx cache r2 c-in t
                                    (w-data weights (str prefix ".pool.weight"))
                                    c-in 3
                                    (w-data weights (str prefix ".pool.bias"))
                                    {:stride 2 :padding 1 :output-padding 1 :groups c-in})
             r2)
        r4 (run-conv1d! ctx cache r3 c-in t-out
                        (w-data weights (str prefix ".conv1.weight"))
                        c-out 3
                        (w-data weights (str prefix ".conv1.bias"))
                        {:stride 1 :padding 1})
        r5 (adain1d-ct r4 c-out t-out s
                       (w-data weights (str prefix ".norm2.fc.weight"))
                       (w-data weights (str prefix ".norm2.fc.bias")))
        r6 (leaky-relu-arr r5 0.2)
        res (run-conv1d! ctx cache r6 c-out t-out
                         (w-data weights (str prefix ".conv2.weight"))
                         c-out 3
                         (w-data weights (str prefix ".conv2.bias"))
                         {:stride 1 :padding 1})
        ;; Shortcut branch
        sc0 (if upsample? (upsample-nearest-2x x c-in t) x)
        sc (if learned-sc?
             (run-conv1d! ctx cache sc0 c-in t-out
                          (w-data weights (str prefix ".conv1x1.weight"))
                          c-out 1 nil {:stride 1 :padding 0})
             sc0)
        inv-sqrt2 (/ 1.0 (Math/sqrt 2.0))
        n (* c-out t-out)
        out (float-array n)]
    (dotimes [i n]
      (aset out i (float (* (+ (double (aget res i)) (double (aget sc i))) inv-sqrt2))))
    out))

(defn- expand-by-durations
  "Applies alignment matrix `X [C, T] @ pred_aln_trg [T, F]` by repeating column `t` `pred-dur[t]` times."
  ^floats [^floats x-ct c t pred-dur total-frames]
  (let [c (long c)
        t (long t)
        f (long total-frames)
        out (float-array (* c f))]
    (dotimes [ci c]
      (let [in-base (* ci t)
            out-base (* ci f)]
        (loop [ti 0
               fi 0]
          (when (< ti t)
            (let [v (aget x-ct (+ in-base ti))
                  dur (long (nth pred-dur ti))]
              (dotimes [k dur]
                (aset out (+ out-base fi k) v))
              (recur (inc ti) (+ fi dur)))))))
    out))

;; Stage 2: ProsodyPredictor

(defn- run-prosody-predictor!
  [ctx cache weights ^floats d-en t ^floats s-prosody speed]
  (let [t (long t)
        speed (double speed)
        ;; DurationEncoder: 3x (BiLSTM + AdaLayerNorm + cat style)
        x0 (cat-style-tc (transpose-2d d-en 512 t) t 512 s-prosody)
        d (loop [i 0
                 x x0]
            (if (>= i 3)
              x
              (let [lstm-idx (* 2 i)
                    aln-idx (inc lstm-idx)
                    h (run-bilstm-by-prefix! ctx cache weights
                                             (str "predictor.text_encoder.lstms." lstm-idx)
                                             t 640 256 x)
                    n (ada-layer-norm-tc h t 512 s-prosody
                                         (w-data weights (str "predictor.text_encoder.lstms." aln-idx ".fc.weight"))
                                         (w-data weights (str "predictor.text_encoder.lstms." aln-idx ".fc.bias")))
                    c (cat-style-tc n t 512 s-prosody)]
                (recur (inc i) c))))
        x-dur (run-bilstm-by-prefix! ctx cache weights "predictor.lstm" t 640 256 d)
        dur-logits (run-linear! ctx cache x-dur t 512
                                (w-data weights "predictor.duration_proj.linear_layer.weight")
                                50
                                (w-data weights "predictor.duration_proj.linear_layer.bias"))
        pred-dur (mapv (fn [ti]
                         (let [base (* (long ti) 50)
                               s-sum (loop [k 0 acc 0.0]
                                       (if (>= k 50)
                                         acc
                                         (let [v (double (aget dur-logits (+ base k)))
                                               sig (/ 1.0 (+ 1.0 (Math/exp (- v))))]
                                           (recur (inc k) (+ acc sig)))))]
                           (max 1 (long (Math/rint (/ s-sum speed))))))
                       (range t))
        total-frames (long (reduce + 0 pred-dur))
        d-ct (transpose-2d d t 640)
        en (expand-by-durations d-ct 640 t pred-dur total-frames)
        ;; F0Ntrain
        shared-out (transpose-2d
                    (run-bilstm-by-prefix! ctx cache weights "predictor.shared"
                                           total-frames 640 256
                                           (transpose-2d en 640 total-frames))
                    total-frames 512)
        f0-0 (run-adain-resblk1d! ctx cache weights "predictor.F0.0" shared-out 512 512 total-frames s-prosody false)
        f0-1 (run-adain-resblk1d! ctx cache weights "predictor.F0.1" f0-0 512 256 total-frames s-prosody true)
        f0-2 (run-adain-resblk1d! ctx cache weights "predictor.F0.2" f0-1 256 256 (* 2 total-frames) s-prosody false)
        f0-pred (run-conv1d! ctx cache f0-2 256 (* 2 total-frames)
                             (w-data weights "predictor.F0_proj.weight")
                             1 1
                             (w-data weights "predictor.F0_proj.bias")
                             {:stride 1 :padding 0})
        n-0 (run-adain-resblk1d! ctx cache weights "predictor.N.0" shared-out 512 512 total-frames s-prosody false)
        n-1 (run-adain-resblk1d! ctx cache weights "predictor.N.1" n-0 512 256 total-frames s-prosody true)
        n-2 (run-adain-resblk1d! ctx cache weights "predictor.N.2" n-1 256 256 (* 2 total-frames) s-prosody false)
        n-pred (run-conv1d! ctx cache n-2 256 (* 2 total-frames)
                            (w-data weights "predictor.N_proj.weight")
                            1 1
                            (w-data weights "predictor.N_proj.bias")
                            {:stride 1 :padding 0})]
    {:d d
     :duration-logits dur-logits
     :pred-dur pred-dur
     :total-frames total-frames
     :en en
     :f0-pred f0-pred
     :n-pred n-pred}))

;; Stage 3: TextEncoder

(defn- run-text-encoder!
  [ctx cache weights input-ids pred-dur total-frames]
  (let [t (count input-ids)
        emb-w (w-data weights "text_encoder.embedding.weight")
        x-tc (float-array (* t 512))
        _ (dotimes [ti t]
            (System/arraycopy emb-w (* (long (nth input-ids ti)) 512) x-tc (* ti 512) 512))
        x-ct (loop [i 0
                    x (transpose-2d x-tc t 512)]
               (if (>= i 3)
                 x
                 (let [c (run-conv1d! ctx cache x 512 t
                                      (w-data weights (str "text_encoder.cnn." i ".0.weight"))
                                      512 5
                                      (w-data weights (str "text_encoder.cnn." i ".0.bias"))
                                      {:stride 1 :padding 2})
                       n (channel-layer-norm c 512 t
                                             (w-data weights (str "text_encoder.cnn." i ".1.gamma"))
                                             (w-data weights (str "text_encoder.cnn." i ".1.beta"))
                                             1e-5)
                       a (leaky-relu-arr n 0.2)]
                   (recur (inc i) a))))
        t-en (transpose-2d
              (run-bilstm-by-prefix! ctx cache weights "text_encoder.lstm" t 512 256
                                     (transpose-2d x-ct 512 t))
              t 512)
        asr (expand-by-durations t-en 512 t pred-dur total-frames)]
    {:t-en t-en
     :asr asr}))

;; Stage 4: Decoder + iSTFTNet Generator

(defn- interp-linear-1d
  "Exact PyTorch `F.interpolate(..., mode='linear', align_corners=False)` on `[C, L_in]` -> `[C, L_out]`."
  ^doubles [^doubles x c l-in l-out]
  (let [c (long c)
        l-in (long l-in)
        l-out (long l-out)
        scale (/ (double l-in) (double l-out))
        out (double-array (* c l-out))]
    (dotimes [ci c]
      (let [in-base (* ci l-in)
            out-base (* ci l-out)]
        (dotimes [j l-out]
          (let [src (- (* (+ (double j) 0.5) scale) 0.5)
                src-c (max 0.0 (min (double (dec l-in)) src))
                i0 (long (Math/floor src-c))
                i1 (min (dec l-in) (inc i0))
                w (- src-c (double i0))
                v (+ (* (- 1.0 w) (aget x (+ in-base i0)))
                     (* w (aget x (+ in-base i1))))]
            (aset out (+ out-base j) v)))))
    out))

(defn- run-hn-nsf-source
  "Exact Kokoro `SourceModuleHnNSF` (upsample_scale=300, harmonic_num=8, sr=24000).
   Supports `:deterministic? true` (zero phase init & zero noise for exact PyTorch parity)
   or seeded natural noise (`:deterministic? false :seed 2026`)."
  ^floats [weights ^floats f0-pred {:keys [deterministic? seed]
                                    :or {deterministic? false seed 2026}}]
  (let [n-frames (alength f0-pred)
        scale 300
        n-samples (* n-frames scale)
        n-harm 9
        sr 24000.0
        amp 0.1
        noise-std 0.003
        v-thresh 10.0
        rng (when-not deterministic? (java.util.Random. (long seed)))
        ;; Nearest-neighbor upsample F0 by 300 -> [n-samples]
        f0-up (double-array n-samples)
        uv (double-array n-samples)
        _ (dotimes [fi n-frames]
            (let [fv (double (aget f0-pred fi))
                  v (if (> fv v-thresh) 1.0 0.0)
                  base (* fi scale)]
              (dotimes [s scale]
                (aset f0-up (+ base s) fv)
                (aset uv (+ base s) v))))
        ;; rad_values [n-harm, n-samples] = (f0 * mult / sr) % 1
        rad (double-array (* n-harm n-samples))
        _ (dotimes [h n-harm]
            (let [mult (double (inc h))
                  base (* h n-samples)
                  r-ini (if (or deterministic? (zero? h)) 0.0 (.nextDouble ^java.util.Random rng))]
              (dotimes [t n-samples]
                (let [v (/ (* (aget f0-up t) mult) sr)
                      frac (- v (Math/floor v))
                      frac (if (zero? t) (+ frac r-ini) frac)]
                  (aset rad (+ base t) frac)))))
        ;; Downsample by 1/300 -> cumsum * 2*pi -> *300 -> upsample by 300
        rad-down (interp-linear-1d rad n-harm n-samples n-frames)
        phase-down (double-array (* n-harm n-frames))
        _ (dotimes [h n-harm]
            (let [base (* h n-frames)]
              (loop [fi 0 acc 0.0]
                (when (< fi n-frames)
                  (let [acc2 (+ acc (aget rad-down (+ base fi)))]
                    (aset phase-down (+ base fi) (* acc2 2.0 Math/PI (double scale)))
                    (recur (inc fi) acc2))))))
        phase-up (interp-linear-1d phase-down n-harm n-frames n-samples)
        ;; Combine harmonics with l_linear [1, 9] + bias [1] + tanh
        lin-w (w-data weights "decoder.generator.m_source.l_linear.weight")
        lin-b (double (aget (w-data weights "decoder.generator.m_source.l_linear.bias") 0))
        har-source (float-array n-samples)]
    (dotimes [t n-samples]
      (let [u (aget uv t)
            n-amp (+ (* u noise-std) (* (- 1.0 u) (/ amp 3.0)))
            acc (loop [h 0 s lin-b]
                  (if (>= h n-harm)
                    s
                    (let [sw (* (Math/sin (aget phase-up (+ (* h n-samples) t))) amp u)
                          sw (if deterministic?
                               sw
                               (+ sw (* n-amp (.nextGaussian ^java.util.Random rng))))]
                      (recur (inc h) (+ s (* sw (double (aget lin-w h))))))))]
        (aset har-source t (float (Math/tanh acc)))))
    har-source))

(defn- run-forward-stft
  "Exact PyTorch `TorchSTFT.transform` (`n_fft=20, hop_length=5, center=True, pad_mode='reflect'`).
   Returns flat `[22, frames]` float-array (`[mag(11), phase(11)]`)."
  ^floats [^floats wav]
  (let [n (alength wav)
        n-fft 20
        hop 5
        pad 10
        n-bins 11
        padded-len (+ n (* 2 pad))
        padded (double-array padded-len)
        _ (dotimes [i pad]
            (aset padded i (double (aget wav (- pad i))))
            (aset padded (+ pad n i) (double (aget wav (- n 2 i)))))
        _ (dotimes [i n]
            (aset padded (+ pad i) (double (aget wav i))))
        frames (inc (quot (- padded-len n-fft) hop))
        win (hann-window n-fft)
        cos-tbl (double-array (* n-bins n-fft))
        sin-tbl (double-array (* n-bins n-fft))
        _ (dotimes [k n-bins]
            (dotimes [j n-fft]
              (let [ang (/ (* 2.0 Math/PI (double k) (double j)) (double n-fft))
                    w (aget win j)
                    c-val (* w (Math/cos ang))
                    ;; Exact 0.0 for DC (k=0) and Nyquist (k=n_fft/2) so im never gets +/-1e-16 sign flips
                    s-val (if (or (zero? k) (= k (quot n-fft 2)))
                            0.0
                            (* -1.0 w (Math/sin ang)))]
                (aset cos-tbl (+ (* k n-fft) j) c-val)
                (aset sin-tbl (+ (* k n-fft) j) s-val))))
        out (float-array (* 2 n-bins frames))]
    (dotimes [f frames]
      (let [f-start (* f hop)]
        (dotimes [k n-bins]
          (let [tbl-base (* k n-fft)]
            (loop [j 0 re 0.0 im 0.0]
              (if (>= j n-fft)
                (let [mag (Math/hypot re im)
                      ph (cond
                           (and (< (Math/abs re) 1e-12) (< (Math/abs im) 1e-12)) 0.0
                           (and (< (Math/abs im) 1e-12) (< re 0.0)) Math/PI
                           :else (Math/atan2 im re))]
                  (aset out (+ (* k frames) f) (float mag))
                  (aset out (+ (* (+ n-bins k) frames) f) (float ph)))
                (let [x (aget padded (+ f-start j))]
                  (recur (inc j)
                         (+ re (* x (aget cos-tbl (+ tbl-base j))))
                         (+ im (* x (aget sin-tbl (+ tbl-base j))))))))))))
    out))

(defn- run-adain-resblock1!
  "Kokoro iSTFTNet `AdaINResBlock1` (3 dilated conv1 + 3 conv2 + Snake1D + AdaIN1d)."
  ^floats [ctx cache weights ^String prefix ^floats x c t k dilations ^floats s]
  (let [c (long c)
        t (long t)
        k (long k)]
    (loop [j 0
           cur x]
      (if (>= j 3)
        cur
        (let [d (long (nth dilations j))
              pad1 (quot (- (* k d) d) 2)
              pad2 (quot (dec k) 2)
              xt1 (adain1d-ct cur c t s
                              (w-data weights (str prefix ".adain1." j ".fc.weight"))
                              (w-data weights (str prefix ".adain1." j ".fc.bias")))
              xt2 (snake1d-arr xt1 c t (w-data weights (str prefix ".alpha1." j)))
              xt3 (run-conv1d! ctx cache xt2 c t
                               (w-data weights (str prefix ".convs1." j ".weight"))
                               c k
                               (w-data weights (str prefix ".convs1." j ".bias"))
                               {:stride 1 :padding pad1 :dilation d})
              xt4 (adain1d-ct xt3 c t s
                              (w-data weights (str prefix ".adain2." j ".fc.weight"))
                              (w-data weights (str prefix ".adain2." j ".fc.bias")))
              xt5 (snake1d-arr xt4 c t (w-data weights (str prefix ".alpha2." j)))
              xt6 (run-conv1d! ctx cache xt5 c t
                               (w-data weights (str prefix ".convs2." j ".weight"))
                               c k
                               (w-data weights (str prefix ".convs2." j ".bias"))
                               {:stride 1 :padding pad2 :dilation 1})]
          (recur (inc j) (add-arrays cur xt6)))))))

(defn- run-decoder!
  [ctx cache weights ^floats asr ^floats f0-pred ^floats n-pred total-frames ^floats s-dec opts]
  (let [f (long total-frames)
        f2 (* 2 f)
        f0-c (run-conv1d! ctx cache f0-pred 1 f2
                          (w-data weights "decoder.F0_conv.weight")
                          1 3
                          (w-data weights "decoder.F0_conv.bias")
                          {:stride 2 :padding 1})
        n-c (run-conv1d! ctx cache n-pred 1 f2
                         (w-data weights "decoder.N_conv.weight")
                         1 3
                         (w-data weights "decoder.N_conv.bias")
                         {:stride 2 :padding 1})
        x-enc-in (cat-channels [asr f0-c n-c])
        dec-encode (run-adain-resblk1d! ctx cache weights "decoder.encode" x-enc-in 514 1024 f s-dec false)
        asr-res (run-conv1d! ctx cache asr 512 f
                             (w-data weights "decoder.asr_res.0.weight")
                             64 1
                             (w-data weights "decoder.asr_res.0.bias")
                             {:stride 1 :padding 0})
        d0 (run-adain-resblk1d! ctx cache weights "decoder.decode.0"
                                (cat-channels [dec-encode asr-res f0-c n-c]) 1090 1024 f s-dec false)
        d1 (run-adain-resblk1d! ctx cache weights "decoder.decode.1"
                                (cat-channels [d0 asr-res f0-c n-c]) 1090 1024 f s-dec false)
        d2 (run-adain-resblk1d! ctx cache weights "decoder.decode.2"
                                (cat-channels [d1 asr-res f0-c n-c]) 1090 1024 f s-dec false)
        dec-decode (run-adain-resblk1d! ctx cache weights "decoder.decode.3"
                                        (cat-channels [d2 asr-res f0-c n-c]) 1090 512 f s-dec true)
        ;; Generator
        har-source (run-hn-nsf-source weights f0-pred opts)
        har (run-forward-stft har-source)
        l-har (quot (alength har) 22)
        ;; Upsample stage 0: [512, 2F] -> [256, 20F]
        x0 (leaky-relu-arr dec-decode 0.1)
        xs0-c (run-conv1d! ctx cache har 22 l-har
                           (w-data weights "decoder.generator.noise_convs.0.weight")
                           256 12
                           (w-data weights "decoder.generator.noise_convs.0.bias")
                           {:stride 6 :padding 3})
        l0 (quot (alength xs0-c) 256)
        xs0 (run-adain-resblock1! ctx cache weights "decoder.generator.noise_res.0" xs0-c 256 l0 7 [1 3 5] s-dec)
        up0 (run-conv-transpose1d! ctx cache x0 512 f2
                                   (w-data weights "decoder.generator.ups.0.weight")
                                   256 20
                                   (w-data weights "decoder.generator.ups.0.bias")
                                   {:stride 10 :padding 5})
        x0-sum (add-arrays up0 xs0)
        rb0 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.0" x0-sum 256 l0 3 [1 3 5] s-dec)
        rb1 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.1" x0-sum 256 l0 7 [1 3 5] s-dec)
        rb2 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.2" x0-sum 256 l0 11 [1 3 5] s-dec)
        x0-out (let [n (alength rb0)
                     out (float-array n)]
                 (dotimes [i n]
                   (aset out i (float (/ (+ (double (aget rb0 i)) (double (aget rb1 i)) (double (aget rb2 i))) 3.0))))
                 out)
        ;; Upsample stage 1: [256, 20F] -> [128, 120F + 1]
        x1 (leaky-relu-arr x0-out 0.1)
        xs1-c (run-conv1d! ctx cache har 22 l-har
                           (w-data weights "decoder.generator.noise_convs.1.weight")
                           128 1
                           (w-data weights "decoder.generator.noise_convs.1.bias")
                           {:stride 1 :padding 0})
        l1 (quot (alength xs1-c) 128)
        xs1 (run-adain-resblock1! ctx cache weights "decoder.generator.noise_res.1" xs1-c 128 l1 11 [1 3 5] s-dec)
        up1 (run-conv-transpose1d! ctx cache x1 256 l0
                                   (w-data weights "decoder.generator.ups.1.weight")
                                   128 12
                                   (w-data weights "decoder.generator.ups.1.bias")
                                   {:stride 6 :padding 3})
        up1-pad (reflection-pad-left-1 up1 128 (quot (alength up1) 128))
        x1-sum (add-arrays up1-pad xs1)
        rb3 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.3" x1-sum 128 l1 3 [1 3 5] s-dec)
        rb4 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.4" x1-sum 128 l1 7 [1 3 5] s-dec)
        rb5 (run-adain-resblock1! ctx cache weights "decoder.generator.resblocks.5" x1-sum 128 l1 11 [1 3 5] s-dec)
        x1-out (let [n (alength rb3)
                     out (float-array n)]
                 (dotimes [i n]
                   (aset out i (float (/ (+ (double (aget rb3 i)) (double (aget rb4 i)) (double (aget rb5 i))) 3.0))))
                 out)
        ;; Post conv + exp(mag) & sin(phase) -> CustomSTFT inverse
        x-post-in (leaky-relu-arr x1-out 0.01)
        x-post (run-conv1d! ctx cache x-post-in 128 l1
                            (w-data weights "decoder.generator.conv_post.weight")
                            22 7
                            (w-data weights "decoder.generator.conv_post.bias")
                            {:stride 1 :padding 3})
        n-bins 11
        spec (float-array (* n-bins l1))
        phase (float-array (* n-bins l1))
        _ (dotimes [i (* n-bins l1)]
            (aset spec i (float (Math/exp (double (aget x-post i)))))
            (aset phase i (float (Math/sin (double (aget x-post (+ (* n-bins l1) i)))))))
        audio (run-custom-istft! ctx spec phase {:frames l1 :n-fft 20 :hop-length 5})]
    {:dec-encode dec-encode
     :dec-decode dec-decode
     :har-source har-source
     :har har
     :gen-spec spec
     :gen-phase phase
     :audio audio}))

;; ---------------------------------------------------------------------------
;; 9. High-Level Kokoro-82M Public API
;; ---------------------------------------------------------------------------

(defn load-kokoro-weights!
  "Loads all 459 weight-norm-folded FP32 tensors from `kokoro-v1_0-folded.safetensors`
   via Panama FFM zero-copy mmap."
  [safetensors-path]
  (read-safetensors-f32 safetensors-path))

(defn load-voice-pack!
  "Loads a Kokoro-82M voice pack `.safetensors` (`[510, 1, 256]` FP32 embedding table)."
  [voice-safetensors-path]
  (let [tensors (read-safetensors-f32 voice-safetensors-path)
        entry (or (get tensors "voice") (first (vals tensors)))]
    (when-not entry
      (throw (ex-info "Empty voice pack safetensors" {:path voice-safetensors-path})))
    entry))

(defn select-voice-style
  "Selects the `[256]` style vector for a phoneme sequence of length `n-phonemes`
   (excluding BOS/EOS `0` tokens, matching Kokoro `KPipeline`: `voice[len(ps) - 1]`)."
  ^floats [voice-pack n-phonemes]
  (let [^floats data (:data voice-pack)
        shape (:shape voice-pack)
        max-idx (dec (long (first shape)))
        idx (max 0 (min max-idx (dec (long n-phonemes))))
        out (float-array 256)]
    (System/arraycopy data (* idx 256) out 0 256)
    out))

(defn synthesize-speech!
  "End-to-end Kokoro-82M speech synthesis on `:uop-cpu`.

   Parameters:
   - `weights`: map loaded by `load-kokoro-weights!`
   - `voice-pack`: map loaded by `load-voice-pack!`
   - `text`: English text string (ignored if `:phonemes` is explicitly provided)
   - `opts`: optional map:
     - `:speed` (default `1.0`)
     - `:phonemes` (explicit Kokoro IPA phoneme string, bypassing `text->phonemes`)
     - `:deterministic?` (default `false`; set `true` for zero-noise exact PyTorch parity)
     - `:seed` (default `2026`, RNG seed for hn-NSF unvoiced/voiced noise)
     - `:return-intermediates?` (default `false`; includes stage tensors for parity checks)
     - `:ctx` (optional pre-initialized `:uop-cpu` context)

   Returns `{:pcm float-array :wav-bytes byte-array :sample-rate 24000
             :duration-sec double :phonemes str :input-ids vec :pred-dur vec
             :latency-ms double}` (plus `:intermediates` when requested)."
  ([weights voice-pack text]
   (synthesize-speech! weights voice-pack text {}))
  ([weights voice-pack text {:keys [speed phonemes deterministic? seed return-intermediates? ctx kernel-cache]
                             :or {speed 1.0 deterministic? false seed 2026 return-intermediates? false}}]
   (let [t0 (System/nanoTime)
         ph (or phonemes (phonemizer/text->phonemes text))
         input-ids (phonemizer/phonemes->input-ids ph)
         n-phonemes (- (count input-ids) 2)
         t (count input-ids)
         style-256 (select-voice-style voice-pack n-phonemes)
         s-dec (let [a (float-array 128)] (System/arraycopy style-256 0 a 0 128) a)
         s-prosody (let [a (float-array 128)] (System/arraycopy style-256 128 a 0 128) a)
         ctx (or ctx (ein/init-backend! :uop-cpu {:quiet? true}))
         own-cache? (nil? kernel-cache)
         cache (or kernel-cache (atom {}))]
     (try
       (let [s1 (run-albert! ctx cache weights input-ids)
             s2 (run-prosody-predictor! ctx cache weights (:d-en s1) t s-prosody (double speed))
             s3 (run-text-encoder! ctx cache weights input-ids (:pred-dur s2) (:total-frames s2))
             s4 (run-decoder! ctx cache weights (:asr s3) (:f0-pred s2) (:n-pred s2)
                              (:total-frames s2) s-dec
                              {:deterministic? deterministic? :seed seed})
             ^floats pcm (:audio s4)
             wav-bytes (pcm-f32->wav-bytes pcm 24000)
             latency-ms (/ (double (- (System/nanoTime) t0)) 1e6)
             base {:pcm pcm
                   :wav-bytes wav-bytes
                   :sample-rate 24000
                   :duration-sec (/ (double (alength pcm)) 24000.0)
                   :phonemes ph
                   :input-ids input-ids
                   :pred-dur (:pred-dur s2)
                   :latency-ms latency-ms}]
         (if return-intermediates?
           (assoc base :intermediates
                  {:style-256 style-256
                   :bert-dur (:bert-dur s1)
                   :d-en (:d-en s1)
                   :d (:d s2)
                   :duration-logits (:duration-logits s2)
                   :en (:en s2)
                   :f0-pred (:f0-pred s2)
                   :n-pred (:n-pred s2)
                   :t-en (:t-en s3)
                   :asr (:asr s3)
                   :dec-encode (:dec-encode s4)
                   :dec-decode (:dec-decode s4)
                   :har-source (:har-source s4)
                   :har (:har s4)
                   :gen-spec (:gen-spec s4)
                   :gen-phase (:gen-phase s4)})
           base))
       (finally
         (when own-cache?
           (close-kernel-cache! cache)))))))

;; ---------------------------------------------------------------------------
;; 10. M5b: Full 459-Tensor :uop-webgpu Graph Compiler & Bundle Exporter
;; ---------------------------------------------------------------------------

(defn read-safetensors-manifest
  "Reads the JSON header of a `.safetensors` file (zero weight data copy) and returns
   `{tensor-name {:offset long :byte-length long :shape [...] :dtype str}}`."
  [safetensors-path]
  (let [hdr (st/read-header safetensors-path)
        data-base (+ 8 (long (:header-size hdr)))
        meta-map (:metadata hdr)]
    (into (sorted-map)
          (for [[k info] meta-map
                :when (not= k "__metadata__")]
            (let [[off-start off-end] (or (get info "data_offsets") (:data_offsets info))
                  sh (mapv long (or (get info "shape") (:shape info)))
                  dt (str (or (get info "dtype") (:dtype info)))]
              [k {:offset (+ data-base (long off-start))
                  :byte-length (- (long off-end) (long off-start))
                  :shape sh
                  :dtype dt}])))))

(defn kokoro-active-weight-keys
  "Returns the exact sorted vector of all 457 active inference weight tensor keys
   used by the full Kokoro-82M forward pass (all 459 folded tensors minus the 2
   unused `bert.pooler.{weight,bias}` tensors)."
  []
  (let [bert-pfx "bert.encoder.albert_layer_groups.0.albert_layers.0."
        bilstm-keys (fn [pfx]
                      [(str pfx ".weight_ih_l0") (str pfx ".weight_hh_l0")
                       (str pfx ".bias_ih_l0") (str pfx ".bias_hh_l0")
                       (str pfx ".weight_ih_l0_reverse") (str pfx ".weight_hh_l0_reverse")
                       (str pfx ".bias_ih_l0_reverse") (str pfx ".bias_hh_l0_reverse")])
        adain-blk-keys (fn [pfx learned-sc? upsample?]
                         (cond-> [(str pfx ".norm1.fc.weight") (str pfx ".norm1.fc.bias")
                                  (str pfx ".conv1.weight") (str pfx ".conv1.bias")
                                  (str pfx ".norm2.fc.weight") (str pfx ".norm2.fc.bias")
                                  (str pfx ".conv2.weight") (str pfx ".conv2.bias")]
                           learned-sc? (conj (str pfx ".conv1x1.weight"))
                           upsample? (into [(str pfx ".pool.weight") (str pfx ".pool.bias")])))
        resblock1-keys (fn [pfx]
                         (vec
                          (mapcat (fn [j]
                                    [(str pfx ".adain1." j ".fc.weight")
                                     (str pfx ".adain1." j ".fc.bias")
                                     (str pfx ".alpha1." j)
                                     (str pfx ".convs1." j ".weight")
                                     (str pfx ".convs1." j ".bias")
                                     (str pfx ".adain2." j ".fc.weight")
                                     (str pfx ".adain2." j ".fc.bias")
                                     (str pfx ".alpha2." j)
                                     (str pfx ".convs2." j ".weight")
                                     (str pfx ".convs2." j ".bias")])
                                  (range 3))))]
    (vec
     (sort
      (distinct
       (concat
        ;; Stage 1: CustomALBERT + bert_encoder
        ["bert.embeddings.word_embeddings.weight"
         "bert.embeddings.position_embeddings.weight"
         "bert.embeddings.token_type_embeddings.weight"
         "bert.embeddings.LayerNorm.weight"
         "bert.embeddings.LayerNorm.bias"
         "bert.encoder.embedding_hidden_mapping_in.weight"
         "bert.encoder.embedding_hidden_mapping_in.bias"
         (str bert-pfx "attention.query.weight") (str bert-pfx "attention.query.bias")
         (str bert-pfx "attention.key.weight") (str bert-pfx "attention.key.bias")
         (str bert-pfx "attention.value.weight") (str bert-pfx "attention.value.bias")
         (str bert-pfx "attention.dense.weight") (str bert-pfx "attention.dense.bias")
         (str bert-pfx "attention.LayerNorm.weight") (str bert-pfx "attention.LayerNorm.bias")
         (str bert-pfx "ffn.weight") (str bert-pfx "ffn.bias")
         (str bert-pfx "ffn_output.weight") (str bert-pfx "ffn_output.bias")
         (str bert-pfx "full_layer_layer_norm.weight") (str bert-pfx "full_layer_layer_norm.bias")
         "bert_encoder.weight" "bert_encoder.bias"]
        ;; Stage 2: ProsodyPredictor
        (mapcat (fn [i]
                  (concat (bilstm-keys (str "predictor.text_encoder.lstms." (* 2 i)))
                          [(str "predictor.text_encoder.lstms." (inc (* 2 i)) ".fc.weight")
                           (str "predictor.text_encoder.lstms." (inc (* 2 i)) ".fc.bias")]))
                (range 3))
        (bilstm-keys "predictor.lstm")
        ["predictor.duration_proj.linear_layer.weight"
         "predictor.duration_proj.linear_layer.bias"]
        (bilstm-keys "predictor.shared")
        (adain-blk-keys "predictor.F0.0" false false)
        (adain-blk-keys "predictor.F0.1" true true)
        (adain-blk-keys "predictor.F0.2" false false)
        ["predictor.F0_proj.weight" "predictor.F0_proj.bias"]
        (adain-blk-keys "predictor.N.0" false false)
        (adain-blk-keys "predictor.N.1" true true)
        (adain-blk-keys "predictor.N.2" false false)
        ["predictor.N_proj.weight" "predictor.N_proj.bias"]
        ;; Stage 3: TextEncoder
        ["text_encoder.embedding.weight"]
        (mapcat (fn [i]
                  [(str "text_encoder.cnn." i ".0.weight")
                   (str "text_encoder.cnn." i ".0.bias")
                   (str "text_encoder.cnn." i ".1.gamma")
                   (str "text_encoder.cnn." i ".1.beta")])
                (range 3))
        (bilstm-keys "text_encoder.lstm")
        ;; Stage 4: Decoder + iSTFTNet Generator
        ["decoder.F0_conv.weight" "decoder.F0_conv.bias"
         "decoder.N_conv.weight" "decoder.N_conv.bias"
         "decoder.asr_res.0.weight" "decoder.asr_res.0.bias"]
        (adain-blk-keys "decoder.encode" true false)
        (adain-blk-keys "decoder.decode.0" true false)
        (adain-blk-keys "decoder.decode.1" true false)
        (adain-blk-keys "decoder.decode.2" true false)
        (adain-blk-keys "decoder.decode.3" true true)
        ["decoder.generator.m_source.l_linear.weight"
         "decoder.generator.m_source.l_linear.bias"
         "decoder.generator.noise_convs.0.weight" "decoder.generator.noise_convs.0.bias"
         "decoder.generator.noise_convs.1.weight" "decoder.generator.noise_convs.1.bias"
         "decoder.generator.ups.0.weight" "decoder.generator.ups.0.bias"
         "decoder.generator.ups.1.weight" "decoder.generator.ups.1.bias"
         "decoder.generator.conv_post.weight" "decoder.generator.conv_post.bias"]
        (resblock1-keys "decoder.generator.noise_res.0")
        (resblock1-keys "decoder.generator.noise_res.1")
        (mapcat #(resblock1-keys (str "decoder.generator.resblocks." %)) (range 6))))))))

(defn- compile-uop-template->wgsl
  "Compiles a single UOp AST template into deduplicated WGSL shader(s) + multi-step
   WebGPU dispatch plan, using 64-thread workgroups for non-reduction kernels >= 64
   elements so Intel/AMD/Apple WebGPU adapters maximize SIMD occupancy."
  [shaders-atom template-name in-spec ast out-vars]
  (let [g (uop-lower/ast->uop-graph template-name in-spec ast out-vars)
        sched (schedule/schedule-graph g)
        steps
        (mapv (fn [k]
                (let [ok0 (opt/optimize-kernel k {:target :rocm})
                      out-sz (long (get-in ok0 [:rangeified :out-size] 0))
                      ok (if (and (not (:has-group? ok0)) (>= out-sz 64))
                           (assoc ok0 :local-size [64 1 1])
                           ok0)
                      w (render/render-wgsl ok)
                      skey (:kernel-hash w)]
                  (swap! shaders-atom assoc skey (:source w))
                  {:name (:fn-name w)
                   :shader-key skey
                   :buffer-slots (:buffer-slots w)
                   :grid (:global-size w)
                   :local (:local-size w)}))
              (:kernels sched))
        bufs (into (sorted-map)
                   (for [[slot {:keys [name dtype shape size role]}] (:buffers sched)]
                     [slot {:name (clojure.core/name name)
                            :dtype (clojure.core/name dtype)
                            :shape shape
                            :size (long size)
                            :role (clojure.core/name role)}]))]
    {:template template-name
     :invar-slots (into {} (for [[k v] (:invar-slots sched)] [(clojure.core/name k) v]))
     :output-slots (into {} (for [[k v] (:output-slots sched)] [(clojure.core/name k) v]))
     :buffers bufs
     :steps steps}))

(defn- linear-template-spec [rows in-dim out-dim]
  {:name (str "linear_" rows "_" in-dim "_" out-dim)
   :in-spec [[:X [:tensor [rows in-dim] :f32]]
             [:W [:tensor [out-dim in-dim] :f32]]
             [:B [:tensor [out-dim] :f32]]]
   :ast [:block {:name :linear}
         [:= [:P :t :o] [:X :t :i] [:W :o :i]]
         [:= [:Y :t :o] [:P :t :o]]
         [:= [:Y :t :o] [:B :o]]]
   :outs [:Y]})

(defn- conv1d-template-spec [c-in c-out t-in k stride padding dilation groups has-bias?]
  (let [c-in-g (quot (long c-in) (long groups))]
    {:name (str "conv1d_" c-in "_" c-out "_" t-in "_k" k "_s" stride "_p" padding "_d" dilation "_g" groups (if has-bias? "_b" "_nb"))
     :in-spec (if has-bias?
                [[:X [:tensor [1 c-in t-in] :f32]]
                 [:W [:tensor [c-out c-in-g k] :f32]]
                 [:B [:tensor [c-out] :f32]]]
                [[:X [:tensor [1 c-in t-in] :f32]]
                 [:W [:tensor [c-out c-in-g k] :f32]]])
     :ast (if has-bias?
            [:steps [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :cig :k] [:B :co]
                     {:stride stride :padding padding :dilation dilation :groups groups}]]
            [:steps [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :cig :k]
                     {:stride stride :padding padding :dilation dilation :groups groups}]])
     :outs [:Y]}))

(defn- convt1d-template-spec [c-in c-out t-in k stride padding out-pad dilation groups has-bias?]
  (let [c-out-g (quot (long c-out) (long groups))]
    {:name (str "convt1d_" c-in "_" c-out "_" t-in "_k" k "_s" stride "_p" padding "_op" out-pad "_g" groups (if has-bias? "_b" "_nb"))
     :in-spec (if has-bias?
                [[:X [:tensor [1 c-in t-in] :f32]]
                 [:W [:tensor [c-in c-out-g k] :f32]]
                 [:B [:tensor [c-out] :f32]]]
                [[:X [:tensor [1 c-in t-in] :f32]]
                 [:W [:tensor [c-in c-out-g k] :f32]]])
     :ast (if has-bias?
            [:steps [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :cog :k] [:B :co]
                     {:stride stride :padding padding :output-padding out-pad :dilation dilation :groups groups}]]
            [:steps [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :cog :k]
                     {:stride stride :padding padding :output-padding out-pad :dilation dilation :groups groups}]])
     :outs [:Y]}))

(defn- adain1d-template-spec [c t]
  {:name (str "adain1d_" c "_" t)
   :in-spec [[:X [:tensor [1 c t] :f32]]
             [:G [:tensor [1 c] :f32]]
             [:B [:tensor [1 c] :f32]]]
   :ast (adain1d-ast :Y :X :G :B {:eps 1e-5})
   :outs [:Y]})

(defn compile-kokoro-full-webgpu-graph
  "Compiles the full 459-tensor Kokoro-82M graph stages (`bert` 12 shared layers +
   `bert_encoder`, `text_encoder` Conv1d+BiLSTM, `predictor` Duration/F0/N,
   `decoder` AdaIN-ResBlocks + `generator` Upsample ConvTranspose1d + 6x AdaINResBlock1
   + `conv_post` + `CustomSTFT`) into self-contained, subgroup-free `:uop-webgpu` WGSL
   shaders, kernel dispatch templates, and weight-offset manifests for `(t-tok, f-frames)`."
  [{:keys [t-tok f-frames weights-path]
    :or {t-tok 32 f-frames 128}}]
  (let [t (long t-tok)
        f (long f-frames)
        f2 (* 2 f)
        l0 (* 20 f)
        l1 (+ (* 120 f) 1)
        out-samples (* 600 f)
        shaders-atom (atom (sorted-map))
        specs (concat
               ;; Linear projections (ALBERT + bert_encoder + duration_proj + all 6 BiLSTM input projs)
               [(linear-template-spec t 128 768)
                (linear-template-spec t 768 768)
                (linear-template-spec t 768 2048)
                (linear-template-spec t 2048 768)
                (linear-template-spec t 768 512)
                (linear-template-spec t 512 50)
                (linear-template-spec t 640 1024)
                (linear-template-spec t 512 1024)
                (linear-template-spec f 640 1024)]
               ;; LSTM cell step (H=256, shared across all 6 BiLSTMs)
               [{:name "lstm_cell_256"
                 :in-spec [[:Pre_t [:tensor [1024] :f32]]
                           [:H_prev [:tensor [256] :f32]]
                           [:C_prev [:tensor [256] :f32]]
                           [:W_hh [:tensor [1024 256] :f32]]]
                 :ast (lstm-cell-step-ast 256)
                 :outs [:H_new :C_new]}]
               ;; Conv1d (TextEncoder + Predictor F0/N + Decoder + Generator)
               [(conv1d-template-spec 512 512 t 5 1 2 1 1 true)
                (conv1d-template-spec 512 512 f 3 1 1 1 1 true)
                (conv1d-template-spec 512 256 f2 3 1 1 1 1 true)
                (conv1d-template-spec 512 256 f2 1 1 0 1 1 false)
                (conv1d-template-spec 256 256 f2 3 1 1 1 1 true)
                (conv1d-template-spec 256 1 f2 1 1 0 1 1 true)
                (conv1d-template-spec 1 1 f2 3 2 1 1 1 true)
                (conv1d-template-spec 512 64 f 1 1 0 1 1 true)
                (conv1d-template-spec 514 1024 f 3 1 1 1 1 true)
                (conv1d-template-spec 514 1024 f 1 1 0 1 1 false)
                (conv1d-template-spec 1024 1024 f 3 1 1 1 1 true)
                (conv1d-template-spec 1090 1024 f 3 1 1 1 1 true)
                (conv1d-template-spec 1090 1024 f 1 1 0 1 1 false)
                (conv1d-template-spec 1090 512 f2 3 1 1 1 1 true)
                (conv1d-template-spec 1090 512 f2 1 1 0 1 1 false)
                (conv1d-template-spec 512 512 f2 3 1 1 1 1 true)
                (conv1d-template-spec 22 256 l1 12 6 3 1 1 true)
                (conv1d-template-spec 256 256 l0 3 1 1 1 1 true)
                (conv1d-template-spec 256 256 l0 3 1 3 3 1 true)
                (conv1d-template-spec 256 256 l0 3 1 5 5 1 true)
                (conv1d-template-spec 256 256 l0 7 1 3 1 1 true)
                (conv1d-template-spec 256 256 l0 7 1 9 3 1 true)
                (conv1d-template-spec 256 256 l0 7 1 15 5 1 true)
                (conv1d-template-spec 256 256 l0 11 1 5 1 1 true)
                (conv1d-template-spec 256 256 l0 11 1 15 3 1 true)
                (conv1d-template-spec 256 256 l0 11 1 25 5 1 true)
                (conv1d-template-spec 22 128 l1 1 1 0 1 1 true)
                (conv1d-template-spec 128 128 l1 3 1 1 1 1 true)
                (conv1d-template-spec 128 128 l1 3 1 3 3 1 true)
                (conv1d-template-spec 128 128 l1 3 1 5 5 1 true)
                (conv1d-template-spec 128 128 l1 7 1 3 1 1 true)
                (conv1d-template-spec 128 128 l1 7 1 9 3 1 true)
                (conv1d-template-spec 128 128 l1 7 1 15 5 1 true)
                (conv1d-template-spec 128 128 l1 11 1 5 1 1 true)
                (conv1d-template-spec 128 128 l1 11 1 15 3 1 true)
                (conv1d-template-spec 128 128 l1 11 1 25 5 1 true)
                (conv1d-template-spec 128 22 l1 7 1 3 1 1 true)]
               ;; ConvTranspose1d (pool upsamples + generator ups.0/ups.1 + CustomSTFT inverse)
               [(convt1d-template-spec 512 512 f 3 2 1 1 1 512 true)
                (convt1d-template-spec 1090 1090 f 3 2 1 1 1 1090 true)
                (convt1d-template-spec 512 256 f2 20 10 5 0 1 1 true)
                (convt1d-template-spec 256 128 l0 12 6 3 0 1 1 true)
                (convt1d-template-spec 22 1 l1 20 5 10 0 1 1 false)]
               ;; AdaIN1d (InstanceNorm1d + style affine across Predictor, Decoder, Generator)
               [(adain1d-template-spec 512 f)
                (adain1d-template-spec 256 f2)
                (adain1d-template-spec 514 f)
                (adain1d-template-spec 1024 f)
                (adain1d-template-spec 1090 f)
                (adain1d-template-spec 512 f2)
                (adain1d-template-spec 256 l0)
                (adain1d-template-spec 128 l1)])
        kernels (into (sorted-map)
                      (for [{:keys [name in-spec ast outs]} specs]
                        [name (compile-uop-template->wgsl shaders-atom name in-spec ast outs)]))
        dispatches (vec (mapcat :steps (vals kernels)))
        active-weights (kokoro-active-weight-keys)
        weight-manifest (when weights-path
                          (let [m (read-safetensors-manifest weights-path)]
                            (doseq [wk active-weights]
                              (when-not (contains? m wk)
                                (throw (ex-info (str "Missing Kokoro weight in safetensors: " wk)
                                                {:key wk :weights-path weights-path}))))
                            m))]
    (cond-> {:engine "clj-einsum:uop-webgpu"
             :model "Kokoro-82M"
             :t-tok t
             :f-frames f
             :l0 l0
             :l-har l1
             :out-samples out-samples
             :n-fft 20
             :hop-length 5
             :sample-rate 24000
             :shaders @shaders-atom
             :kernels kernels
             :dispatches dispatches
             :active-weight-keys active-weights}
      weight-manifest (assoc :weight-manifest weight-manifest))))

(defn compile-kokoro-full-webgpu-buckets
  "Pre-compiles full 459-tensor Kokoro-82M `:uop-webgpu` WGSL bundles for fixed
   `frame-buckets` (default `[128 256 512]`), with a shared top-level `:weight-manifest`
   resolved against `weights-path` when supplied."
  ([] (compile-kokoro-full-webgpu-buckets {}))
  ([{:keys [frame-buckets t-tok weights-path]
     :or {frame-buckets [128 256 512] t-tok 32}}]
   (let [weight-manifest (when weights-path (read-safetensors-manifest weights-path))
         buckets (into (sorted-map)
                       (for [b frame-buckets]
                         [b (compile-kokoro-full-webgpu-graph {:t-tok t-tok :f-frames b})]))]
     (cond-> {:engine "clj-einsum:uop-webgpu"
              :model "Kokoro-82M"
              :t-tok (long t-tok)
              :frame-buckets (vec frame-buckets)
              :buckets buckets}
       weight-manifest (assoc :weight-manifest weight-manifest)))))

(defn export-kokoro-webgpu-bundle!
  "Compiles and exports a self-contained Kokoro-82M `:uop-webgpu` JSON manifest to `out-path`."
  [out-path opts]
  (let [bundle (if (:frame-buckets opts)
                 (compile-kokoro-full-webgpu-buckets opts)
                 (compile-kokoro-full-webgpu-graph opts))
        json-str (json/write-str bundle)
        bs (.getBytes json-str "UTF-8")
        f (io/file out-path)]
    (when-let [parent (.getParentFile f)]
      (.mkdirs parent))
    (spit f json-str)
    {:path (.getAbsolutePath f)
     :bytes (alength bs)
     :shader-count (if (:buckets bundle)
                     (reduce + 0 (map #(count (:shaders %)) (vals (:buckets bundle))))
                     (count (:shaders bundle)))
     :weight-count (count (:weight-manifest bundle))}))

;; ---------------------------------------------------------------------------
;; Option B: Uniform-Parameterized Dynamic-Shape WGSL Bundle (Zero Server)
;; ---------------------------------------------------------------------------

(def ^:private kokoro-dynamic-wgsl-shaders
  "Subgroup-free, uniform-parameterized WGSL compute shaders for Kokoro-82M
   dynamic-shape inference (`t_tok`, `f_frames`, `l0`, `l1` passed via WebGPU
   uniform buffers so ONE tiny static bundle handles arbitrary utterance lengths)."
  {"linear_dyn"
   "struct Params { rows: u32, in_dim: u32, out_dim: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 64u;
  let total = p.rows * p.out_dim;
  if (i >= total) { return; }
  let r = i / p.out_dim;
  let o = i % p.out_dim;
  let x_off = r * p.in_dim;
  let w_off = o * p.in_dim;
  var acc = b_buf[o];
  for (var k: u32 = 0u; k < p.in_dim; k = k + 1u) {
    acc = acc + x_buf[x_off + k] * w_buf[w_off + k];
  }
  out_buf[i] = acc;
}"

   "conv1d_dyn"
   "struct Params {
  c_in: u32, c_out: u32, t_in: u32, t_out: u32,
  k: u32, stride: u32, pad: u32, dil: u32,
  groups: u32, has_bias: u32, _p0: u32, _p1: u32
};
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 64u;
  let total = p.c_out * p.t_out;
  if (i >= total) { return; }
  let co = i / p.t_out;
  let to = i % p.t_out;
  let c_out_g = p.c_out / p.groups;
  let c_in_g = p.c_in / p.groups;
  let g = co / c_out_g;
  let ci_base = g * c_in_g;
  var acc = 0.0f;
  if (p.has_bias != 0u) { acc = b_buf[co]; }
  for (var cig: u32 = 0u; cig < c_in_g; cig = cig + 1u) {
    let x_row = (ci_base + cig) * p.t_in;
    let w_row = (co * c_in_g + cig) * p.k;
    for (var ki: u32 = 0u; ki < p.k; ki = ki + 1u) {
      let ti = i32(to * p.stride) + i32(ki * p.dil) - i32(p.pad);
      if (ti >= 0 && ti < i32(p.t_in)) {
        acc = acc + x_buf[x_row + u32(ti)] * w_buf[w_row + ki];
      }
    }
  }
  out_buf[i] = acc;
}"

   "convt1d_dyn"
   "struct Params {
  c_in: u32, c_out: u32, t_in: u32, t_out: u32,
  k: u32, stride: u32, pad: u32, groups: u32,
  has_bias: u32, _p0: u32, _p1: u32, _p2: u32
};
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 64u;
  let total = p.c_out * p.t_out;
  if (i >= total) { return; }
  let co = i / p.t_out;
  let to = i % p.t_out;
  let c_out_g = p.c_out / p.groups;
  let c_in_g = p.c_in / p.groups;
  let g = co / c_out_g;
  let cog = co % c_out_g;
  let ci_base = g * c_in_g;
  var acc = 0.0f;
  if (p.has_bias != 0u) { acc = b_buf[co]; }
  for (var cig: u32 = 0u; cig < c_in_g; cig = cig + 1u) {
    let ci = ci_base + cig;
    let x_row = ci * p.t_in;
    let w_row = (ci * c_out_g + cog) * p.k;
    for (var ki: u32 = 0u; ki < p.k; ki = ki + 1u) {
      let num = i32(to + p.pad) - i32(ki);
      if (num >= 0 && (num % i32(p.stride)) == 0) {
        let ti = num / i32(p.stride);
        if (ti < i32(p.t_in)) {
          acc = acc + x_buf[x_row + u32(ti)] * w_buf[w_row + ki];
        }
      }
    }
  }
  out_buf[i] = acc;
}"

   "adain1d_dyn"
   "struct Params { c: u32, t: u32, eps: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> g_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;
var<workgroup> smem: array<f32, 64>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let ci = wid.x;
  if (ci >= p.c) { return; }
  let base = ci * p.t;
  var s = 0.0f;
  var idx = lid.x;
  loop {
    if (idx >= p.t) { break; }
    s = s + x_buf[base + idx];
    idx = idx + 64u;
  }
  smem[lid.x] = s;
  workgroupBarrier();
  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { smem[lid.x] = smem[lid.x] + smem[lid.x + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let mean = smem[0] / f32(p.t);
  workgroupBarrier();
  var vs = 0.0f;
  idx = lid.x;
  loop {
    if (idx >= p.t) { break; }
    let d = x_buf[base + idx] - mean;
    vs = vs + d * d;
    idx = idx + 64u;
  }
  smem[lid.x] = vs;
  workgroupBarrier();
  stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) { smem[lid.x] = smem[lid.x] + smem[lid.x + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_std = inverseSqrt(smem[0] / f32(p.t) + p.eps);
  let scale = 1.0f + g_buf[ci];
  let bias = b_buf[ci];
  idx = lid.x;
  loop {
    if (idx >= p.t) { break; }
    out_buf[base + idx] = scale * ((x_buf[base + idx] - mean) * inv_std) + bias;
    idx = idx + 64u;
  }
}"})

(defn compile-kokoro-dynamic-webgpu-bundle
  "Compiles a single, compact, shape-independent Kokoro-82M `:uop-webgpu-dynamic`
   WGSL bundle (4 uniform-parameterized dynamic shaders + UOp-compiled `lstm_cell_256`).
   Enables 100% serverless browser WebGPU TTS for arbitrary utterance lengths."
  []
  (let [shaders-atom (atom (sorted-map))
        lstm-kernel (compile-uop-template->wgsl
                     shaders-atom
                     "lstm_cell_256"
                     [[:Pre_t [:tensor [1024] :f32]]
                      [:H_prev [:tensor [256] :f32]]
                      [:C_prev [:tensor [256] :f32]]
                      [:W_hh [:tensor [1024 256] :f32]]]
                     (lstm-cell-step-ast 256)
                     [:H_new :C_new])]
    {:engine "clj-einsum:uop-webgpu-dynamic"
     :model "Kokoro-82M"
     :n-fft 20
     :hop-length 5
     :sample-rate 24000
     :dynamic-shaders (into (sorted-map) kokoro-dynamic-wgsl-shaders)
     :shaders @shaders-atom
     :kernels {"lstm_cell_256" lstm-kernel}}))

(defn export-kokoro-dynamic-webgpu-bundle!
  "Exports the single static uniform-parameterized Kokoro-82M WGSL bundle JSON to `out-path`."
  [out-path]
  (let [bundle (compile-kokoro-dynamic-webgpu-bundle)
        json-str (json/write-str bundle)
        bs (.getBytes json-str "UTF-8")
        f (io/file out-path)]
    (when-let [parent (.getParentFile f)]
      (.mkdirs parent))
    (spit f json-str)
    {:path (.getAbsolutePath f)
     :bytes (alength bs)
     :dynamic-shader-count (count (:dynamic-shaders bundle))
     :uop-shader-count (count (:shaders bundle))}))
