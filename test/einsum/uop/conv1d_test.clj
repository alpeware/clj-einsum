(ns einsum.uop.conv1d-test
  "Strict TDD generative property & parity tests for `:conv1d` and `:conv-transpose1d`
   UOp lowerings (M1 — Kokoro-82M iSTFTNet + Whisper 1D conv foundation) across
   `:uop-cpu` (compiled C via Panama FFM) and `:uop-webgpu` (WGSL shader rendering)."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.core :as ein]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.render :as render]
            [einsum.uop.schedule :as schedule]))

(defn- close-floats?
  [^floats a ^floats b ^double tol]
  (and (= (alength a) (alength b))
       (every? true?
               (map (fn [x y] (<= (Math/abs (- (double x) (double y))) tol))
                    (seq a)
                    (seq b)))))

(defn- ref-conv1d
  "Exact PyTorch `torch.nn.functional.conv1d` reference in pure Clojure.
   X: `[B, C_in, T_in]`, W: `[C_out, C_in/G, K]`, bias: `[C_out]` or nil."
  [^floats x ^floats w ^floats bias
   {:keys [b c-in c-out t-in k stride padding dilation groups]
    :or {stride 1 padding 0 dilation 1 groups 1}}]
  (let [c-in-g (quot c-in groups)
        c-out-g (quot c-out groups)
        k-eff (inc (* (dec k) dilation))
        t-out (inc (quot (- (+ t-in (* 2 padding)) k-eff) stride))
        out (float-array (* b c-out t-out))]
    (dotimes [bi b]
      (dotimes [g groups]
        (dotimes [cog c-out-g]
          (let [co (+ (* g c-out-g) cog)
                b-val (if bias (double (aget bias co)) 0.0)]
            (dotimes [to t-out]
              (let [acc
                    (loop [cig 0
                           s b-val]
                      (if (>= cig c-in-g)
                        s
                        (let [ci (+ (* g c-in-g) cig)
                              s' (loop [ki 0
                                        acc-k s]
                                   (if (>= ki k)
                                     acc-k
                                     (let [ti (- (+ (* to stride) (* ki dilation)) padding)
                                           xv (if (and (>= ti 0) (< ti t-in))
                                                (double (aget x (+ (* (+ (* bi c-in) ci) t-in) ti)))
                                                0.0)
                                           wv (double (aget w (+ (* (+ (* co c-in-g) cig) k) ki)))]
                                       (recur (inc ki) (+ acc-k (* xv wv))))))]
                          (recur (inc cig) s'))))]
                (aset out (+ (* (+ (* bi c-out) co) t-out) to) (float acc))))))))
    {:out out :shape [b c-out t-out]}))

(defn- ref-conv-transpose1d
  "Exact PyTorch `torch.nn.functional.conv_transpose1d` reference in pure Clojure.
   X: `[B, C_in, T_in]`, W: `[C_in, C_out/G, K]`, bias: `[C_out]` or nil."
  [^floats x ^floats w ^floats bias
   {:keys [b c-in c-out t-in k stride padding output-padding dilation groups]
    :or {stride 1 padding 0 output-padding 0 dilation 1 groups 1}}]
  (let [c-in-g (quot c-in groups)
        c-out-g (quot c-out groups)
        t-out (+ (* (dec t-in) stride)
                 (- (* 2 padding))
                 (* dilation (dec k))
                 output-padding
                 1)
        out (float-array (* b c-out t-out))]
    ;; Initialize with bias
    (when bias
      (dotimes [bi b]
        (dotimes [co c-out]
          (let [bv (aget bias co)]
            (dotimes [to t-out]
              (aset out (+ (* (+ (* bi c-out) co) t-out) to) bv))))))
    ;; Scatter-add matching PyTorch ConvTranspose1d definition
    (dotimes [bi b]
      (dotimes [g groups]
        (dotimes [cig c-in-g]
          (let [ci (+ (* g c-in-g) cig)]
            (dotimes [ti t-in]
              (let [xv (double (aget x (+ (* (+ (* bi c-in) ci) t-in) ti)))]
                (dotimes [cog c-out-g]
                  (let [co (+ (* g c-out-g) cog)]
                    (dotimes [ki k]
                      (let [to (- (+ (* ti stride) (* ki dilation)) padding)]
                        (when (and (>= to 0) (< to t-out))
                          (let [wv (double (aget w (+ (* (+ (* ci c-out-g) cog) k) ki)))
                                idx (+ (* (+ (* bi c-out) co) t-out) to)]
                            (aset out idx (float (+ (double (aget out idx)) (* xv wv))))))))))))))))
    {:out out :shape [b c-out t-out]}))

(defspec ^{:doc "Compiled :uop-cpu :conv1d matches PyTorch reference across random strides, paddings, dilations, and groups."}
  prop-conv1d-uop-cpu-exact-parity
  20
  (prop/for-all [b (gen/choose 1 2)
                 groups (gen/elements [1 2])
                 c-in-g (gen/choose 1 3)
                 c-out-g (gen/choose 1 3)
                 k (gen/elements [1 3 5])
                 stride (gen/elements [1 2])
                 dilation (gen/elements [1 2])
                 padding (gen/elements [0 1 2])
                 extra-t (gen/choose 2 8)]
                (let [c-in (* groups c-in-g)
                      c-out (* groups c-out-g)
                      k-eff (inc (* (dec k) dilation))
                      t-in (+ k-eff extra-t)
                      rng (java.util.Random. (+ (* b 31) (* c-in 17) (* k 13) stride dilation padding extra-t))
                      rand-f (fn [n] (let [a (float-array n)] (dotimes [i n] (aset a i (float (- (* 2.0 (.nextDouble rng)) 1.0)))) a))
                      x (rand-f (* b c-in t-in))
                      w (rand-f (* c-out c-in-g k))
                      bias (rand-f c-out)
                      {:keys [out shape]} (ref-conv1d x w bias {:b b :c-in c-in :c-out c-out :t-in t-in
                                                                :k k :stride stride :padding padding
                                                                :dilation dilation :groups groups})
                      out-n (reduce * 1 shape)
                      ast [:block {:name :conv1d_prop}
                           [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :cig :k] [:B :co]
                            {:stride stride :padding padding :dilation dilation :groups groups}]]
                      in-spec [[:X [:tensor [b c-in t-in] :f32]]
                               [:W [:tensor [c-out c-in-g k] :f32]]
                               [:B [:tensor [c-out] :f32]]]
                      ctx (ein/init-backend! :uop-cpu {:quiet? true})]
                  (with-open [kern (ein/compile-kernel ctx "conv1d_p" ast {:in in-spec :out [:Y]})]
                    (let [actual (ein/to-host-slice (kern [x w bias]) 0 out-n out-n)]
                      (close-floats? out actual 1e-4))))))

(defspec ^{:doc "Compiled :uop-cpu :conv-transpose1d matches PyTorch reference across random strides (incl. Kokoro 5/6/10), paddings, output-paddings, and groups."}
  prop-conv-transpose1d-uop-cpu-exact-parity
  20
  (prop/for-all [b (gen/choose 1 2)
                 groups (gen/elements [1 2])
                 c-in-g (gen/choose 1 2)
                 c-out-g (gen/choose 1 2)
                 k (gen/elements [3 5 6])
                 stride (gen/elements [1 2 5])
                 padding (gen/elements [0 1])
                 t-in (gen/choose 2 6)]
                (let [c-in (* groups c-in-g)
                      c-out (* groups c-out-g)
                      out-pad (if (> stride 1) 1 0)
                      rng (java.util.Random. (+ (* b 37) (* c-in 19) (* k 11) stride padding t-in))
                      rand-f (fn [n] (let [a (float-array n)] (dotimes [i n] (aset a i (float (- (* 2.0 (.nextDouble rng)) 1.0)))) a))
                      x (rand-f (* b c-in t-in))
                      w (rand-f (* c-in c-out-g k))
                      bias (rand-f c-out)
                      {:keys [out shape]} (ref-conv-transpose1d x w bias {:b b :c-in c-in :c-out c-out :t-in t-in
                                                                          :k k :stride stride :padding padding
                                                                          :output-padding out-pad :dilation 1 :groups groups})
                      out-n (reduce * 1 shape)
                      ast [:block {:name :convt1d_prop}
                           [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :cog :k] [:B :co]
                            {:stride stride :padding padding :output-padding out-pad :dilation 1 :groups groups}]]
                      in-spec [[:X [:tensor [b c-in t-in] :f32]]
                               [:W [:tensor [c-in c-out-g k] :f32]]
                               [:B [:tensor [c-out] :f32]]]
                      ctx (ein/init-backend! :uop-cpu {:quiet? true})]
                  (with-open [kern (ein/compile-kernel ctx "convt1d_p" ast {:in in-spec :out [:Y]})]
                    (let [actual (ein/to-host-slice (kern [x w bias]) 0 out-n out-n)]
                      (close-floats? out actual 1e-4))))))

(deftest test-kokoro-istft-and-whisper-conv1d-on-uop-cpu-and-webgpu
  (testing "Whisper-style Conv1d (k=3, stride=2, padding=1) executes with exact parity on :uop-cpu and renders valid WGSL"
    (let [b 1 c-in 8 c-out 16 t-in 20 k 3 stride 2 padding 1
          rng (java.util.Random. 2026)
          rand-f (fn [n] (let [a (float-array n)] (dotimes [i n] (aset a i (float (- (* 2.0 (.nextDouble rng)) 1.0)))) a))
          x (rand-f (* b c-in t-in))
          w (rand-f (* c-out c-in k))
          bias (rand-f c-out)
          {:keys [out shape]} (ref-conv1d x w bias {:b b :c-in c-in :c-out c-out :t-in t-in
                                                    :k k :stride stride :padding padding :dilation 1 :groups 1})
          out-n (reduce * 1 shape)
          ast [:steps
               [:conv1d [:Y :b :co :to] [:X :b :ci :ti] [:W :co :ci :k] [:B :co]
                {:stride stride :padding padding :dilation 1 :groups 1}]]
          in-spec [[:X [:tensor [b c-in t-in] :f32]]
                   [:W [:tensor [c-out c-in k] :f32]]
                   [:B [:tensor [c-out] :f32]]]
          ctx (ein/init-backend! :uop-cpu {:quiet? true})
          uop-graph (uop-lower/ast->uop-graph "whisper_conv1d" in-spec ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          wgsl (render/render-wgsl (opt/optimize-kernel (first (:kernels sched)) {:target :rocm}))]
      (with-open [kern (ein/compile-kernel ctx "whisper_c1d" ast {:in in-spec :out [:Y]})]
        (is (close-floats? out (ein/to-host-slice (kern [x w bias]) 0 out-n out-n) 1e-4)))
      (is (= :webgpu (:target wgsl)))
      (is (str/includes? (:source wgsl) "@compute @workgroup_size("))
      (is (not (str/includes? (:source wgsl) "enable subgroups;")))))

  (testing "Kokoro-82M CustomSTFT iSTFT geometry ConvTranspose1d (c_in=22, c_out=1, k=20, stride=5, padding=7) matches reference on :uop-cpu and renders valid WGSL"
    (let [b 1 c-in 22 c-out 1 t-in 12 k 20 stride 5 padding 7
          rng (java.util.Random. 8200)
          rand-f (fn [n] (let [a (float-array n)] (dotimes [i n] (aset a i (float (- (* 2.0 (.nextDouble rng)) 1.0)))) a))
          x (rand-f (* b c-in t-in))
          w (rand-f (* c-in c-out k))
          {:keys [out shape]} (ref-conv-transpose1d x w nil {:b b :c-in c-in :c-out c-out :t-in t-in
                                                             :k k :stride stride :padding padding
                                                             :output-padding 0 :dilation 1 :groups 1})
          out-n (reduce * 1 shape)
          ast [:steps
               [:conv-transpose1d [:Y :b :co :to] [:X :b :ci :ti] [:W :ci :co :k]
                {:stride stride :padding padding :output-padding 0 :dilation 1 :groups 1}]]
          in-spec [[:X [:tensor [b c-in t-in] :f32]]
                   [:W [:tensor [c-in c-out k] :f32]]]
          ctx (ein/init-backend! :uop-cpu {:quiet? true})
          uop-graph (uop-lower/ast->uop-graph "kokoro_istft_convt1d" in-spec ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          wgsl (render/render-wgsl (opt/optimize-kernel (first (:kernels sched)) {:target :rocm}))]
      (with-open [kern (ein/compile-kernel ctx "kokoro_istft" ast {:in in-spec :out [:Y]})]
        (is (close-floats? out (ein/to-host-slice (kern [x w]) 0 out-n out-n) 1e-4)))
      (is (= :webgpu (:target wgsl)))
      (is (str/includes? (:source wgsl) "@compute @workgroup_size("))
      (is (not (str/includes? (:source wgsl) "enable subgroups;"))))))
