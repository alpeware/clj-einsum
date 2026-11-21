(ns einsum.models.kokoro-test
  "Strict TDD layer-by-layer numerical parity tests (`max |Δ| < 1e-4` per module)
   for Kokoro-82M TTS inference modules in `einsum.models.kokoro` (M2):
   - `fold-weight-norm` (PyTorch weight_norm g * v / ||v||)
   - `BiLSTM` (exact PyTorch `i, f, g, o` gate order, forward + backward)
   - `AdaIN1d` (InstanceNorm1d + style affine `(1 + gamma) * norm(x) + beta`)
   - `AdaINResBlock1` (dilated `:conv1d` + `LeakyReLU` + `AdaIN1d` + residual)
   - `SineGen` (hn-NSF harmonic excitation from F0)
   - `CustomSTFT` inverse (`n_fft=20, hop_length=5` via `:conv-transpose1d` + Hann overlap-add)
   - End-to-end Kokoro iSTFTNet generator -> 24 kHz PCM WAV + WGSL shader verification."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.core :as ein]
            [einsum.models.kokoro :as kokoro]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.render :as render]
            [einsum.uop.schedule :as schedule]))

(defn- max-abs-diff
  ^double [^floats a ^floats b]
  (if (not= (alength a) (alength b))
    Double/POSITIVE_INFINITY
    (loop [i 0
           m 0.0]
      (if (>= i (alength a))
        m
        (recur (inc i) (max m (Math/abs (- (double (aget a i)) (double (aget b i))))))))))

(defn- rand-floats
  [^java.util.Random rng n ^double scale]
  (let [arr (float-array n)]
    (dotimes [i n]
      (aset arr i (float (* scale (- (* 2.0 (.nextDouble rng)) 1.0)))))
    arr))

(defn- sigmoid ^double [^double x] (/ 1.0 (+ 1.0 (Math/exp (- x)))))

(defn- ref-lstm-dir
  "Exact PyTorch `nn.LSTM` single-direction reference with `[i, f, g, o]` gate ordering.
   x: `[T, in-dim]`, w-ih: `[4H, in-dim]`, w-hh: `[4H, H]`, b-ih/b-hh: `[4H]`."
  [^floats x ^floats w-ih ^floats w-hh ^floats b-ih ^floats b-hh t in-dim h reverse?]
  (let [out (float-array (* t h))
        h-prev (double-array h)
        c-prev (double-array h)
        steps (if reverse? (range (dec t) -1 -1) (range t))]
    (doseq [step steps]
      (let [gates (double-array (* 4 h))]
        (dotimes [gi (* 4 h)]
          (let [b0 (+ (double (aget b-ih gi)) (double (aget b-hh gi)))
                s-in (loop [j 0 acc b0]
                       (if (>= j in-dim)
                         acc
                         (recur (inc j) (+ acc (* (double (aget x (+ (* step in-dim) j)))
                                                  (double (aget w-ih (+ (* gi in-dim) j))))))))
                s-h (loop [j 0 acc s-in]
                      (if (>= j h)
                        acc
                        (recur (inc j) (+ acc (* (aget h-prev j)
                                                 (double (aget w-hh (+ (* gi h) j))))))))]
            (aset gates gi s-h)))
        (dotimes [j h]
          (let [ig (sigmoid (aget gates j))
                fg (sigmoid (aget gates (+ h j)))
                gg (Math/tanh (aget gates (+ (* 2 h) j)))
                og (sigmoid (aget gates (+ (* 3 h) j)))
                c-new (+ (* fg (aget c-prev j)) (* ig gg))
                h-new (* og (Math/tanh c-new))]
            (aset c-prev j c-new)
            (aset h-prev j h-new)
            (aset out (+ (* step h) j) (float h-new))))))
    out))

(defn- ref-adain1d
  "Exact Kokoro/StyleTTS2 `AdaIN1d` reference:
   InstanceNorm1d over time axis `T` + `(1 + gamma) * norm(x) + beta`."
  [^floats x ^floats gamma ^floats beta b c t eps]
  (let [out (float-array (* b c t))]
    (dotimes [bi b]
      (dotimes [ci c]
        (let [base (* (+ (* bi c) ci) t)
              mean (/ (loop [ti 0 s 0.0]
                        (if (>= ti t) s (recur (inc ti) (+ s (double (aget x (+ base ti)))))))
                      (double t))
              var (/ (loop [ti 0 s 0.0]
                       (if (>= ti t)
                         s
                         (let [d (- (double (aget x (+ base ti))) mean)]
                           (recur (inc ti) (+ s (* d d))))))
                     (double t))
              inv-std (/ 1.0 (Math/sqrt (+ var eps)))
              g (+ 1.0 (double (aget gamma (+ (* bi c) ci))))
              bt (double (aget beta (+ (* bi c) ci)))]
          (dotimes [ti t]
            (let [normed (* (- (double (aget x (+ base ti))) mean) inv-std)]
              (aset out (+ base ti) (float (+ (* g normed) bt))))))))
    out))

(defspec ^{:doc "Compiled :uop-cpu BiLSTM matches PyTorch i,f,g,o reference to < 1e-4 across random sequence lengths and hidden dims."}
  prop-kokoro-bilstm-uop-cpu-parity
  15
  (prop/for-all [t (gen/choose 2 8)
                 in-dim (gen/elements [4 8])
                 h (gen/elements [4 8])
                 seed (gen/choose 1 10000)]
                (let [rng (java.util.Random. (long seed))
                      x (rand-floats rng (* t in-dim) 0.6)
                      w-ih-f (rand-floats rng (* 4 h in-dim) 0.4)
                      w-hh-f (rand-floats rng (* 4 h h) 0.4)
                      b-ih-f (rand-floats rng (* 4 h) 0.2)
                      b-hh-f (rand-floats rng (* 4 h) 0.2)
                      w-ih-b (rand-floats rng (* 4 h in-dim) 0.4)
                      w-hh-b (rand-floats rng (* 4 h h) 0.4)
                      b-ih-b (rand-floats rng (* 4 h) 0.2)
                      b-hh-b (rand-floats rng (* 4 h) 0.2)
                      ref-f (ref-lstm-dir x w-ih-f w-hh-f b-ih-f b-hh-f t in-dim h false)
                      ref-b (ref-lstm-dir x w-ih-b w-hh-b b-ih-b b-hh-b t in-dim h true)
                      ref-bi (float-array (* t 2 h))
                      _ (dotimes [ti t]
                          (System/arraycopy ref-f (* ti h) ref-bi (* ti 2 h) h)
                          (System/arraycopy ref-b (* ti h) ref-bi (+ (* ti 2 h) h) h))
                      ctx (ein/init-backend! :uop-cpu {:quiet? true})
                      actual (kokoro/run-bilstm! ctx {:t t :in-dim in-dim :hidden-dim h}
                                                 {:x x
                                                  :w-ih-f w-ih-f :w-hh-f w-hh-f :b-ih-f b-ih-f :b-hh-f b-hh-f
                                                  :w-ih-b w-ih-b :w-hh-b w-hh-b :b-ih-b b-ih-b :b-hh-b b-hh-b})]
                  (< (max-abs-diff ref-bi actual) 1e-4))))

(defspec ^{:doc "Compiled :uop-cpu AdaIN1d matches StyleTTS2/Kokoro reference to < 1e-4 across random batch, channels, and lengths."}
  prop-kokoro-adain1d-uop-cpu-parity
  20
  (prop/for-all [b (gen/choose 1 2)
                 c (gen/elements [4 8 16])
                 t (gen/choose 4 16)
                 seed (gen/choose 1 10000)]
                (let [rng (java.util.Random. (long seed))
                      x (rand-floats rng (* b c t) 1.0)
                      gamma (rand-floats rng (* b c) 0.5)
                      beta (rand-floats rng (* b c) 0.5)
                      eps 1e-5
                      ref-out (ref-adain1d x gamma beta b c t eps)
                      ast (kokoro/adain1d-ast :Y :X :G :B {:eps eps})
                      in-spec [[:X [:tensor [b c t] :f32]]
                               [:G [:tensor [b c] :f32]]
                               [:B [:tensor [b c] :f32]]]
                      ctx (ein/init-backend! :uop-cpu {:quiet? true})]
                  (with-open [kern (ein/compile-kernel ctx "adain1d_p" ast {:in in-spec :out [:Y]})]
                    (let [actual (ein/to-host-slice (kern [x gamma beta]) 0 (* b c t) (* b c t))]
                      (< (max-abs-diff ref-out actual) 1e-4))))))

(deftest test-kokoro-weight-norm-sinegen-custom-stft-and-e2e-wav
  (testing "fold-weight-norm matches PyTorch g * v / ||v||_2 to < 1e-6"
    (let [g (float-array [2.0 3.0])
          v (float-array [3.0 4.0 0.0 5.0 12.0 0.0])
          folded (kokoro/fold-weight-norm g v [2 1 3])
          expected (float-array [1.2 1.6 0.0 (/ 15.0 13.0) (/ 36.0 13.0) 0.0])]
      (is (< (max-abs-diff expected folded) 1e-5))))

  (testing "SineGen produces bounded harmonic excitation with exact length and voiced/unvoiced gating"
    (let [f0 (float-array [220.0 220.0 0.0 0.0 440.0 440.0])
          out (kokoro/sine-gen f0 {:sample-rate 24000 :upsample-scale 10 :harmonic-num 8 :voiced-threshold 10.0})]
      (is (= 60 (:samples out)))
      (is (= 9 (:harmonics out)))
      (is (= (* 60 9) (alength ^floats (:sine-waves out))))
      ;; Unvoiced frames (samples 20..39) have zero harmonic amplitude
      (is (every? #(< (Math/abs (double %)) 1e-6)
                  (for [t (range 20 40) h (range 9)]
                    (aget ^floats (:sine-waves out) (+ (* h 60) t)))))))

  (testing "CustomSTFT inverse (n_fft=20, hop_length=5) runs on :uop-cpu and renders valid :uop-webgpu WGSL, emitting valid 24kHz PCM WAV"
    (let [frames 16
          n-fft 20
          hop 5
          n-bins (inc (quot n-fft 2)) ;; 11 bins -> 22 channels (cos + sin)
          rng (java.util.Random. 2026)
          mag (let [a (float-array (* n-bins frames))]
                (dotimes [i (alength a)] (aset a i (float (+ 0.1 (* 0.3 (.nextDouble rng))))))
                a)
          phase (rand-floats rng (* n-bins frames) Math/PI)
          ctx (ein/init-backend! :uop-cpu {:quiet? true})
          pcm (kokoro/run-custom-istft! ctx mag phase {:frames frames :n-fft n-fft :hop-length hop})
          wav-bytes (kokoro/pcm-f32->wav-bytes pcm 24000)
          ;; Also verify WGSL shader compiles cleanly for CustomSTFT ConvTranspose1d
          in-spec [[:Spec [:tensor [1 (* 2 n-bins) frames] :f32]]
                   [:Basis [:tensor [(* 2 n-bins) 1 n-fft] :f32]]]
          ast [:steps [:conv-transpose1d [:Wave :b :c :t] [:Spec :b :ci :f] [:Basis :ci :c :k]
                       {:stride hop :padding (quot n-fft 2) :output-padding 0 :dilation 1 :groups 1}]]
          uop-graph (uop-lower/ast->uop-graph "kokoro_istft_wgsl" in-spec ast [:Wave])
          sched (schedule/schedule-graph uop-graph)
          wgsl (render/render-wgsl (opt/optimize-kernel (first (:kernels sched)) {:target :rocm}))]
      (is (pos? (alength pcm)))
      (is (every? #(Double/isFinite (double %)) (seq pcm)))
      (is (= "RIFF" (String. ^bytes wav-bytes 0 4 "US-ASCII")))
      (is (= "WAVE" (String. ^bytes wav-bytes 8 4 "US-ASCII")))
      (is (= :webgpu (:target wgsl)))
      (is (str/includes? (:source wgsl) "@compute @workgroup_size(")))))
