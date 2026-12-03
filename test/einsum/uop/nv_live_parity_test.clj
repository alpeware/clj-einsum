(ns einsum.uop.nv-live-parity-test
  "Live NVIDIA hardware numerical parity & throughput suite for EINSUM-BIP-001 (`:uop-nv`).
   Exercises the full Tensor Logic -> UOp -> `:nv` CUDA C -> NVRTC -> PTX -> `libcuda.so.1`
   Driver API pipeline against `:uop-cpu` when an NVIDIA GPU is present; skips cleanly otherwise."
  (:require [clojure.test :refer [deftest is testing]]
            [einsum.core :as ein]
            [einsum.uop.runtime :as rt]))

(defn- max-abs-diff ^double [^floats a ^floats b]
  (let [n (min (alength a) (alength b))]
    (loop [i 0 m 0.0]
      (if (< i n)
        (recur (inc i) (max m (Math/abs (- (double (aget a i)) (double (aget b i))))))
        m))))

(defn- assert-ast-parity!
  [nv-ctx cpu-ctx label ast in-spec out-vars host-inputs out-size tol]
  (with-open [k-nv (ein/compile-kernel nv-ctx label ast {:in in-spec :out out-vars})
              k-cpu (ein/compile-kernel cpu-ctx label ast {:in in-spec :out out-vars})]
    (let [nv-out (ein/to-host-slice (k-nv host-inputs) 0 out-size out-size)
          cpu-out (ein/to-host-slice (k-cpu host-inputs) 0 out-size out-size)
          err (max-abs-diff nv-out cpu-out)]
      (println (format "  [NV-PARITY] %-28s n=%-7d max_abs_err=%.2e (tol=%.1e)" label out-size err tol))
      (is (<= err tol) (str label " exceeded tolerance: " err " > " tol)))))

(deftest nv-live-uop-parity-and-gemm-benchmark-test
  (if-not (rt/nv-available?)
    (println "  [NV-PARITY] Skipping live NVIDIA parity test (no NVIDIA Driver/NVRTC on this host).")
    (let [nv-ctx (ein/init-backend! :uop-nv {:quiet? true})
          cpu-ctx (ein/init-backend! :uop-cpu {:quiet? true})]
      (println "  [NV-PARITY] Platform:" (:platform nv-ctx))
      (is (= :nv (:uop-target nv-ctx)))

      (testing "MatMul + Bias parity [32x64] x [64x48]"
        (let [m 32 k 64 n 48
              a (float-array (map #(float (* 0.05 (Math/sin %))) (range (* m k))))
              b (float-array (map #(float (* 0.05 (Math/cos %))) (range (* k n))))
              bias (float-array (map #(float (* 0.02 (- % 24))) (range n)))
              ast [:block {:name :nv_mm_bias}
                   [:= [:Y :i :j] [:A :i :k] [:B :k :j]]
                   [:= [:Z :i :j] [:Y :i :j]]
                   [:= [:Z :i :j] [:bias :j]]]
              in-spec [[:A [:tensor [m k] :f32]]
                       [:B [:tensor [k n] :f32]]
                       [:bias [:tensor [n] :f32]]]]
          (assert-ast-parity! nv-ctx cpu-ctx "mm_bias_32x64x48" ast in-spec [:Z] [a b bias] (* m n) 1e-4)))

      (testing "Transformer primitives: LayerNorm, RMSNorm, Causal Softmax"
        (let [b 2 p 16 d 64
              x (float-array (map #(float (Math/sin (* 0.13 %))) (range (* b p d))))
              g (float-array (map #(float (+ 0.8 (* 0.01 %))) (range d)))
              bias (float-array (map #(float (* 0.01 (- % 32))) (range d)))
              ast-ln [:block {:name :nv_ln}
                      [:layer-norm [:out :b :p :d] [:x :b :p :d] [:g :d] [:bias :d] {:eps 1e-5}]]
              ast-rms [:block {:name :nv_rms}
                       [:rms-norm [:out :b :p :d] [:x :b :p :d] [:g :d] {:eps 1e-6}]]
              ast-sm [:block {:name :nv_sm}
                      [:softmax [:out :b :p :d] [:x :b :p :d] {:axis -1}]]]
          (assert-ast-parity! nv-ctx cpu-ctx "layer_norm_2x16x64" ast-ln
                              [[:x [:tensor [b p d] :f32]] [:g [:tensor [d] :f32]] [:bias [:tensor [d] :f32]]]
                              [:out] [x g bias] (* b p d) 1e-4)
          (assert-ast-parity! nv-ctx cpu-ctx "rms_norm_2x16x64" ast-rms
                              [[:x [:tensor [b p d] :f32]] [:g [:tensor [d] :f32]]]
                              [:out] [x g] (* b p d) 1e-4)
          (assert-ast-parity! nv-ctx cpu-ctx "softmax_2x16x64" ast-sm
                              [[:x [:tensor [b p d] :f32]]]
                              [:out] [x] (* b p d) 1e-4)))

      (testing "2D F32 GEMM throughput benchmark [512x512] x [512x512] (warmed)"
        (let [m 512 k 512 n 512
              a (float-array (map #(float (* 0.01 (Math/sin %))) (range (* m k))))
              b (float-array (map #(float (* 0.01 (Math/cos %))) (range (* k n))))
              ast [:block {:name :nv_gemm_512}
                   [:= [:Y :i :j] [:A :i :k] [:B :k :j]]]
              in-spec [[:A [:tensor [m k] :f32]]
                       [:B [:tensor [k n] :f32]]]]
          (with-open [k-nv (ein/compile-kernel nv-ctx "gemm_512" ast {:in in-spec :out [:Y]})]
            (let [da (rt/host->device nv-ctx a [m k] :f32)
                  db (rt/host->device nv-ctx b [k n] :f32)]
              (try
                ;; Warmup
                (dotimes [_ 3] (k-nv [da db]))
                (let [iters 20
                      t0 (System/nanoTime)
                      _ (dotimes [_ iters] (k-nv [da db]))
                      dt-ms (/ (- (System/nanoTime) t0) 1e6)
                      per-iter-ms (/ dt-ms iters)
                      flops (* 2.0 m k n)
                      gflops (/ flops (* per-iter-ms 1e6))]
                  (println (format "  [NV-BENCH]  gemm_f32_512x512x512  avg=%.3f ms  throughput=%.1f GFLOPS"
                                   per-iter-ms gflops))
                  (is (pos? gflops)))
                (finally
                  (rt/destroy-buffer! nv-ctx da)
                  (rt/destroy-buffer! nv-ctx db)))))))

      (testing "2D F32 GEMM throughput benchmark [2048x2048] x [2048x2048] (warmed)"
        (let [m 2048 k 2048 n 2048
              a (float-array (map #(float (* 0.005 (Math/sin %))) (range (* m k))))
              b (float-array (map #(float (* 0.005 (Math/cos %))) (range (* k n))))
              ast [:block {:name :nv_gemm_2048}
                   [:= [:Y :i :j] [:A :i :k] [:B :k :j]]]
              in-spec [[:A [:tensor [m k] :f32]]
                       [:B [:tensor [k n] :f32]]]]
          (with-open [k-nv (ein/compile-kernel nv-ctx "gemm_2048" ast {:in in-spec :out [:Y]})]
            (let [da (rt/host->device nv-ctx a [m k] :f32)
                  db (rt/host->device nv-ctx b [k n] :f32)]
              (try
                (dotimes [_ 2] (k-nv [da db]))
                (let [iters 10
                      t0 (System/nanoTime)
                      _ (dotimes [_ iters] (k-nv [da db]))
                      dt-ms (/ (- (System/nanoTime) t0) 1e6)
                      per-iter-ms (/ dt-ms iters)
                      flops (* 2.0 m k n)
                      tflops (/ flops (* per-iter-ms 1e9))]
                  (println (format "  [NV-BENCH]  gemm_f32_2048x2048x2048  avg=%.3f ms  throughput=%.2f TFLOPS"
                                   per-iter-ms tflops))
                  (is (pos? tflops)))
                (finally
                  (rt/destroy-buffer! nv-ctx da)
                  (rt/destroy-buffer! nv-ctx db))))))))))
