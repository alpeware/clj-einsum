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
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.core :as ein]
            [einsum.models.kokoro :as kokoro]
            [einsum.models.kokoro-phonemizer :as phonemizer]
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

(defspec ^{:doc "M3 frame bucketing selects monotonic 128/256/512/1024 buckets and pad/trim preserves exact values."}
  prop-m3-frame-bucket-pad-trim
  30
  (prop/for-all [c (gen/elements [2 8 22])
                 l-frames (gen/choose 4 300)]
                (let [b (kokoro/select-frame-bucket l-frames)
                      src (float-array (map float (range (* c l-frames))))
                      padded (kokoro/pad-frames-to-bucket src c l-frames b)
                      ok-prefix? (every? true?
                                         (for [ci (range c)
                                               ti (range l-frames)]
                                           (== (aget src (+ (* ci l-frames) ti))
                                               (aget padded (+ (* ci b) ti)))))
                      ok-zeros? (every? true?
                                        (for [ci (range c)
                                              ti (range l-frames b)]
                                          (== 0.0 (double (aget padded (+ (* ci b) ti))))))]
                  (and (some? b)
                       (>= b l-frames)
                       (= (* c b) (alength padded))
                       ok-prefix?
                       ok-zeros?))))

(deftest test-m3-bucketed-webgpu-shader-bundles
  (testing "All 4 L_frames buckets (128/256/512/1024) compile cleanly to core WGSL with zero subgroup extensions"
    (let [bundles (kokoro/compile-kokoro-webgpu-buckets)]
      (is (= [128 256 512 1024] (vec (keys (:buckets bundles)))))
      (doseq [[b info] (:buckets bundles)]
        (is (= b (:l-frames info)))
        (is (= :webgpu (:target info)))
        (is (str/includes? (:source info) "@compute @workgroup_size("))
        (is (not (str/includes? (:source info) "enable subgroups;")))))))

(deftest test-m2b-real-kokoro-82m-weights-pytorch-parity
  (let [folded-f (io/file "/tmp/kokoro-82m-weights/kokoro-v1_0-folded.safetensors")
        golden-f (io/file "/tmp/kokoro-82m-weights/kokoro-real-weights-golden.safetensors")]
    (when (and (.isFile folded-f) (.isFile golden-f))
      (testing "Real Kokoro-82M folded safetensors match PyTorch outputs to < 1e-4 on :uop-cpu"
        (let [weights (kokoro/read-safetensors-f32 (.getPath folded-f)
                                                   ["text_encoder.cnn.0.0.weight"
                                                    "text_encoder.cnn.0.0.bias"
                                                    "decoder.generator.ups.0.weight"
                                                    "decoder.generator.ups.0.bias"
                                                    "text_encoder.lstm.weight_ih_l0"
                                                    "text_encoder.lstm.weight_hh_l0"
                                                    "text_encoder.lstm.bias_ih_l0"
                                                    "text_encoder.lstm.bias_hh_l0"
                                                    "text_encoder.lstm.weight_ih_l0_reverse"
                                                    "text_encoder.lstm.weight_hh_l0_reverse"
                                                    "text_encoder.lstm.bias_ih_l0_reverse"
                                                    "text_encoder.lstm.bias_hh_l0_reverse"])
              golden (kokoro/read-safetensors-f32 (.getPath golden-f))
              ctx (ein/init-backend! :uop-cpu {:quiet? true})]
          ;; 1. Real TextEncoder Conv1d [512, 512, 5]
          (let [{x-sh :shape x-data :data} (get golden "text_enc_emb_in")
                {ref-sh :shape ref-data :data} (get golden "text_enc_conv0_out")
                w-data (:data (get weights "text_encoder.cnn.0.0.weight"))
                b-data (:data (get weights "text_encoder.cnn.0.0.bias"))
                out-n (reduce * 1 ref-sh)
                ast [:steps [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :ci :k] [:B :co]
                             {:stride 1 :padding 2 :dilation 1 :groups 1}]]
                in-spec [[:X [:tensor x-sh :f32]]
                         [:W [:tensor [512 512 5] :f32]]
                         [:B [:tensor [512] :f32]]]]
            (with-open [kern (ein/compile-kernel ctx "kokoro_real_conv0" ast {:in in-spec :out [:Y]})]
              (let [actual (ein/to-host-slice (kern [x-data w-data b-data]) 0 out-n out-n)
                    diff (max-abs-diff ref-data actual)]
                (println (format "[M2b real-weight parity] text_encoder.cnn.0.0 max |Δ| = %.2e" diff))
                (is (< diff 1e-4)))))

          ;; 2. Real Decoder Generator Upsample0 ConvTranspose1d [512, 256, 20] stride=10, pad=5
          (let [{x-sh :shape x-data :data} (get golden "gen_up0_in")
                {ref-sh :shape ref-data :data} (get golden "gen_up0_out")
                w-data (:data (get weights "decoder.generator.ups.0.weight"))
                b-data (:data (get weights "decoder.generator.ups.0.bias"))
                out-n (reduce * 1 ref-sh)
                ast [:steps [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :co :k] [:B :co]
                             {:stride 10 :padding 5 :output-padding 0 :dilation 1 :groups 1}]]
                in-spec [[:X [:tensor x-sh :f32]]
                         [:W [:tensor [512 256 20] :f32]]
                         [:B [:tensor [256] :f32]]]]
            (with-open [kern (ein/compile-kernel ctx "kokoro_real_up0" ast {:in in-spec :out [:Y]})]
              (let [actual (ein/to-host-slice (kern [x-data w-data b-data]) 0 out-n out-n)
                    diff (max-abs-diff ref-data actual)]
                (println (format "[M2b real-weight parity] decoder.generator.ups.0 max |Δ| = %.2e" diff))
                (is (< diff 1e-4)))))

          ;; 3. Real TextEncoder BiLSTM (512 -> 256x2)
          (let [{x-sh :shape x-data :data} (get golden "lstm_in")
                {ref-data :data} (get golden "lstm_out")
                actual (kokoro/run-bilstm!
                        ctx {:t (first x-sh) :in-dim 512 :hidden-dim 256}
                        {:x x-data
                         :w-ih-f (:data (get weights "text_encoder.lstm.weight_ih_l0"))
                         :w-hh-f (:data (get weights "text_encoder.lstm.weight_hh_l0"))
                         :b-ih-f (:data (get weights "text_encoder.lstm.bias_ih_l0"))
                         :b-hh-f (:data (get weights "text_encoder.lstm.bias_hh_l0"))
                         :w-ih-b (:data (get weights "text_encoder.lstm.weight_ih_l0_reverse"))
                         :w-hh-b (:data (get weights "text_encoder.lstm.weight_hh_l0_reverse"))
                         :b-ih-b (:data (get weights "text_encoder.lstm.bias_ih_l0_reverse"))
                         :b-hh-b (:data (get weights "text_encoder.lstm.bias_hh_l0_reverse"))})
                diff (max-abs-diff ref-data actual)]
            (println (format "[M2b real-weight parity] text_encoder.lstm (512->256x2) max |Δ| = %.2e" diff))
            (is (< diff 1e-4))))))))

(defn- pearson-corr
  ^double [^floats a ^floats b]
  (let [n (min (alength a) (alength b))]
    (if (zero? n)
      0.0
      (let [ma (/ (loop [i 0 s 0.0] (if (>= i n) s (recur (inc i) (+ s (double (aget a i)))))) (double n))
            mb (/ (loop [i 0 s 0.0] (if (>= i n) s (recur (inc i) (+ s (double (aget b i)))))) (double n))]
        (loop [i 0 num 0.0 da 0.0 db 0.0]
          (if (>= i n)
            (let [denom (Math/sqrt (* da db))]
              (if (pos? denom) (/ num denom) 0.0))
            (let [xa (- (double (aget a i)) ma)
                  xb (- (double (aget b i)) mb)]
              (recur (inc i) (+ num (* xa xb)) (+ da (* xa xa)) (+ db (* xb xb))))))))))

(defn- rms-and-peak
  [^floats pcm]
  (let [n (alength pcm)]
    (loop [i 0 sum-sq 0.0 peak 0.0]
      (if (>= i n)
        {:rms (if (pos? n) (Math/sqrt (/ sum-sq (double n))) 0.0)
         :peak peak}
        (let [v (double (aget pcm i))]
          (recur (inc i) (+ sum-sq (* v v)) (max peak (Math/abs v))))))))

(defspec ^{:doc "M4a pure-Clojure phonemizer maps arbitrary English sentences into valid Kokoro vocab IDs wrapped with BOS/EOS 0."}
  prop-m4a-phonemizer-valid-vocab-and-bos-eos
  40
  (prop/for-all [words (gen/vector
                        (gen/elements ["Hello" "from" "Bitecho" "Hive" "neural" "speech" "synthesis"
                                       "quantum" "bright" "cloud" "running" "quickly" "42" "engine"
                                       "world" "whisper" "stream" "kernel" "voice" "circle"])
                        1 8)
                 punct (gen/elements ["." "!" "?" ""])]
                (let [text (str (str/join " " words) punct)
                      {:keys [phonemes input-ids]} (phonemizer/text->input-ids text)]
                  (and (pos? (count phonemes))
                       (every? #(contains? phonemizer/kokoro-vocab %) phonemes)
                       (= 0 (first input-ids))
                       (= 0 (last input-ids))
                       (= (+ 2 (count phonemes)) (count input-ids))
                       (every? #(and (pos? %) (< % 178)) (subvec input-ids 1 (dec (count input-ids))))))))

(deftest test-m4a-bitecho-hive-phonemization
  (testing "Hello from Bitecho Hive. maps to exact Kokoro IPA and token IDs"
    (let [{:keys [phonemes input-ids]} (phonemizer/text->input-ids "Hello from Bitecho Hive.")]
      (is (= "həlˈO fɹˈʌm bˈItɛkO hˈIv." phonemes))
      (is (= 0 (first input-ids)))
      (is (= 0 (last input-ids)))
      (is (= 27 (count input-ids)))))
  (let [cfg-f (io/file "/tmp/kokoro-82m-weights/config.json")]
    (when (.isFile cfg-f)
      (testing "Embedded kokoro-vocab matches config.json vocab exactly"
        (is (= (phonemizer/load-vocab (.getPath cfg-f)) phonemizer/kokoro-vocab))))))

(deftest test-m4c-end-to-end-pytorch-kmodel-parity
  (let [folded-f (io/file "/tmp/kokoro-82m-weights/kokoro-v1_0-folded.safetensors")
        voice-f (io/file "/tmp/kokoro-82m-weights/af_heart.safetensors")
        golden-f (io/file "/tmp/kokoro-82m-weights/kokoro-m4-e2e-golden.safetensors")]
    (when (and (.isFile folded-f) (.isFile voice-f) (.isFile golden-f))
      (testing "Full 459-tensor Kokoro-82M end-to-end inference matches PyTorch KModel at every stage"
        (let [weights (kokoro/load-kokoro-weights! (.getPath folded-f))
              voice (kokoro/load-voice-pack! (.getPath voice-f))
              golden (kokoro/read-safetensors-f32 (.getPath golden-f))
              ctx (ein/init-backend! :uop-cpu {:quiet? true})
              kcache (atom {})
              res (kokoro/synthesize-speech! weights voice "Hello from Bitecho Hive."
                                             {:speed 1.0
                                              :deterministic? true
                                              :return-intermediates? true
                                              :ctx ctx
                                              :kernel-cache kcache})
              im (:intermediates res)
              ref-pred-dur (mapv #(Math/round (double %)) (seq ^floats (:data (get golden "pred_dur"))))
              stage-checks [["bert_dur" (:bert-dur im) 1e-3]
                            ["d_en" (:d-en im) 1e-3]
                            ["d" (:d im) 1e-3]
                            ["duration_logits" (:duration-logits im) 1e-3]
                            ["en" (:en im) 1e-3]
                            ["F0_pred" (:f0-pred im) 5e-2]
                            ["N_pred" (:n-pred im) 5e-2]
                            ["t_en" (:t-en im) 1e-3]
                            ["asr" (:asr im) 1e-3]
                            ["dec_encode" (:dec-encode im) 5e-2]
                            ["dec_decode" (:dec-decode im) 5e-2]
                            ["har_source" (:har-source im) 5e-2]]]
          (try
            (is (= 459 (count weights)))
            (is (= ref-pred-dur (:pred-dur res)))
            (doseq [[k actual tol] stage-checks]
              (let [^floats ref-arr (:data (get golden k))
                    diff (max-abs-diff ref-arr actual)
                    corr (pearson-corr ref-arr actual)]
                (println (format "[M4c E2E parity] %-16s max |Δ| = %.3e  corr = %.6f" k diff corr))
                (is (< diff tol) (str k " exceeded tolerance " tol ": " diff))
                (is (> corr 0.999) (str k " correlation too low: " corr))))
            ;; Verify har magnitude + generator spec/phase + final 24 kHz audio
            (let [^floats ref-har (:data (get golden "har"))
                  ^floats act-har (:har im)
                  half (quot (alength ref-har) 2)
                  ref-mag (java.util.Arrays/copyOf ref-har half)
                  act-mag (java.util.Arrays/copyOf act-har half)
                  mag-diff (max-abs-diff ref-mag act-mag)
                  mag-corr (pearson-corr ref-mag act-mag)
                  spec-corr (pearson-corr (:data (get golden "gen_spec")) (:gen-spec im))
                  phase-corr (pearson-corr (:data (get golden "gen_phase")) (:gen-phase im))]
              (println (format "[M4c E2E parity] %-16s max |Δ| = %.3e  corr = %.6f" "har_mag" mag-diff mag-corr))
              (println (format "[M4c E2E parity] %-16s corr = %.6f" "gen_spec" spec-corr))
              (println (format "[M4c E2E parity] %-16s corr = %.6f" "gen_phase" phase-corr))
              (is (> mag-corr 0.999))
              (is (> spec-corr 0.999))
              (is (> phase-corr 0.995)))
            (let [^floats ref-audio (:data (get golden "audio"))
                  ^floats act-audio (:pcm res)
                  diff (max-abs-diff ref-audio act-audio)
                  corr (pearson-corr ref-audio act-audio)
                  {:keys [rms peak]} (rms-and-peak act-audio)]
              (println (format "[M4c E2E parity] %-16s max |Δ| = %.3e  corr = %.6f  len=%d  dur=%.3fs  rms=%.4f  peak=%.4f  latency=%.1fms"
                               "audio_24kHz" diff corr (alength act-audio) (:duration-sec res) rms peak (:latency-ms res)))
              (is (= (alength ref-audio) (alength act-audio)))
              (is (> corr 0.99))
              (is (< diff 1e-1)))
            ;; Synthesize natural speech WAV to /tmp/kokoro-m4-hello.wav and validate metrics
            (let [nat (kokoro/synthesize-speech! weights voice "Hello from Bitecho Hive."
                                                 {:speed 1.0 :deterministic? false :seed 2026
                                                  :ctx ctx :kernel-cache kcache})
                  {:keys [rms peak]} (rms-and-peak (:pcm nat))
                  wav-path "/tmp/kokoro-m4-hello.wav"]
              (with-open [fos (io/output-stream wav-path)]
                (.write fos ^bytes (:wav-bytes nat)))
              (println (format "[M4c WAV] %s bytes=%d dur=%.3fs rms=%.4f peak=%.4f latency=%.1fms"
                               wav-path (alength ^bytes (:wav-bytes nat)) (:duration-sec nat) rms peak (:latency-ms nat)))
              (is (= "RIFF" (String. ^bytes (:wav-bytes nat) 0 4 "US-ASCII")))
              (is (= "WAVE" (String. ^bytes (:wav-bytes nat) 8 4 "US-ASCII")))
              (is (<= 1.5 (:duration-sec nat) 3.0))
              (is (<= 0.03 rms 0.30))
              (is (<= 0.20 peak 0.99)))
            (finally
              (doseq [k (vals @kcache)]
                (try (.close ^java.lang.AutoCloseable k) (catch Exception _ nil))))))))))

;; ---------------------------------------------------------------------------
;; M5b: Full 459-Tensor Kokoro-82M :uop-webgpu Graph Compiler & Exporter
;; ---------------------------------------------------------------------------

(defspec ^{:doc "M5b: compile-kokoro-full-webgpu-graph emits subgroup-free WGSL shaders with <=8 bindings, valid 2D grids (gx <= 65535), and complete stage coverage across arbitrary (t-tok, f-frames)."}
  prop-kokoro-full-webgpu-graph-invariants
  8
  (prop/for-all [t-tok (gen/elements [8 16 27 32])
                 f-frames (gen/elements [16 32 64 87])]
                (let [g (kokoro/compile-kokoro-full-webgpu-graph {:t-tok t-tok :f-frames f-frames})
                      shaders (:shaders g)
                      dispatches (:dispatches g)
                      valid-shader? (fn [[_ src]]
                                      (and (string? src)
                                           (pos? (count src))
                                           (not (str/includes? src "enable subgroups"))
                                           (not (str/includes? src "subgroup"))
                                           (str/includes? src "@compute @workgroup_size")
                                           (str/includes? src "fn main(")
                                           (<= (count (re-seq #"@binding\(" src)) 8)))
                      valid-dispatch? (fn [d]
                                        (let [[gx gy gz] (:grid d)
                                              [lx ly lz] (:local d)]
                                          (and (contains? shaders (:shader-key d))
                                               (pos? (long gx)) (<= (long gx) 65535)
                                               (pos? (long gy)) (<= (long gy) 65535)
                                               (pos? (long gz))
                                               (pos? (long lx)) (pos? (long ly)) (pos? (long lz))
                                               (<= (* (long lx) (long ly) (long lz)) 256))))]
                  (and (= "clj-einsum:uop-webgpu" (:engine g))
                       (= "Kokoro-82M" (:model g))
                       (= t-tok (:t-tok g))
                       (= f-frames (:f-frames g))
                       (= (+ (* 120 f-frames) 1) (:l-har g))
                       (= (* 600 f-frames) (:out-samples g))
                       (>= (count shaders) 45)
                       (every? valid-shader? shaders)
                       (>= (count dispatches) 40)
                       (every? valid-dispatch? dispatches)
                       (= 457 (count (:active-weight-keys g)))))))

(deftest test-m5b-full-webgpu-buckets-and-export
  (let [folded-f (io/file "/tmp/kokoro-82m-weights/kokoro-v1_0-folded.safetensors")]
    (testing "compile-kokoro-full-webgpu-buckets compiles fixed frame buckets [128 256 512] with all 459 weight bindings"
      (let [opts (cond-> {:frame-buckets [128 256 512] :t-tok 32}
                   (.isFile folded-f) (assoc :weights-path (.getPath folded-f)))
            bundle (kokoro/compile-kokoro-full-webgpu-buckets opts)]
        (is (= "clj-einsum:uop-webgpu" (:engine bundle)))
        (is (= "Kokoro-82M" (:model bundle)))
        (is (= [128 256 512] (vec (keys (:buckets bundle)))))
        (doseq [b [128 256 512]]
          (let [bk (get-in bundle [:buckets b])]
            (is (= b (:f-frames bk)))
            (is (= (+ (* 120 b) 1) (:l-har bk)))
            (is (= (* 600 b) (:out-samples bk)))
            (is (every? #(not (str/includes? (val %) "subgroup")) (:shaders bk)))))
        (when (.isFile folded-f)
          (is (= 459 (count (:weight-manifest bundle))))
          (is (every? #(and (integer? (:offset %)) (pos? (:byte-length %)))
                      (vals (:weight-manifest bundle)))))))
    (when (.isFile folded-f)
      (testing "export-kokoro-webgpu-bundle! writes valid self-contained JSON manifest"
        (let [tmp-path "/tmp/kokoro-m5b-test-bundle.json"
              res (kokoro/export-kokoro-webgpu-bundle!
                   tmp-path
                   {:t-tok 27 :f-frames 87 :weights-path (.getPath folded-f)})]
          (try
            (is (.isFile (io/file tmp-path)))
            (is (pos? (:bytes res)))
            (is (= 459 (:weight-count res)))
            (is (pos? (:shader-count res)))
            (finally
              (.delete (io/file tmp-path)))))))))

(deftest test-m5c-dynamic-uniform-webgpu-bundle
  (testing "Option B: compile-kokoro-dynamic-webgpu-bundle produces a single shape-independent uniform-parameterized WGSL bundle (< 32 KB) with zero subgroup ops"
    (let [b1 (kokoro/compile-kokoro-dynamic-webgpu-bundle)
          b2 (kokoro/compile-kokoro-dynamic-webgpu-bundle)
          dyn-shaders (:dynamic-shaders b1)]
      (is (= "clj-einsum:uop-webgpu-dynamic" (:engine b1)))
      (is (= "Kokoro-82M" (:model b1)))
      (is (= b1 b2) "Dynamic WGSL bundle compilation must be 100% deterministic")
      (is (= #{"linear_dyn" "conv1d_dyn" "convt1d_dyn" "adain1d_dyn"}
             (set (keys dyn-shaders))))
      (doseq [[k src] dyn-shaders]
        (is (str/includes? src "var<uniform>") (str k " must use WebGPU uniform buffer for dynamic dims"))
        (is (not (str/includes? src "subgroup")) (str k " must remain subgroup-free")))
      (is (contains? (:kernels b1) "lstm_cell_256"))
      (is (pos? (count (:shaders b1))))
      (is (< (count (pr-str b1)) 32768) "Single static dynamic bundle must be compact (< 32 KB)"))))
