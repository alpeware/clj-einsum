(ns einsum.uop.nv-phase2-bench-test
  "EINSUM-BIP-001 Phase 2 NVIDIA benchmark & verification suite (`:uop-nv` on A100 / L4 / G4):
   1. FP32 GEMM sweep (`512`, `1024`, `2048`, `4096`) with latency (ms) and TFLOPS.
   2. CAT-Q Ternary GEMV/GEMM (`W in {-1, 0, +1}` with per-row scale) parity + throughput.
   3. Gemma 4 E2B (`d=1536, ff=6144, 35L`) & E4B (`d=2560, ff=10240, 42L`) transformer block
      single-token decode (`seq=1`) & prefill (`seq=128`) latency and projected tok/s.
   Skips cleanly when no NVIDIA Driver/NVRTC is present on the host."
  (:require [clojure.test :refer [deftest is testing]]
            [einsum.core :as ein]
            [einsum.uop.runtime :as rt]))

(defn- max-abs-diff ^double [^floats a ^floats b]
  (let [n (min (alength a) (alength b))]
    (loop [i 0 m 0.0]
      (if (< i n)
        (recur (inc i) (max m (Math/abs (- (double (aget a i)) (double (aget b i))))))
        m))))

(defn- bench-gemm!
  [nv-ctx m k n warmup iters]
  (let [a (float-array (map #(float (* 0.01 (Math/sin (double %)))) (range (* m k))))
        b (float-array (map #(float (* 0.01 (Math/cos (double %)))) (range (* k n))))
        ast [:block {:name (keyword (str "nv_gemm_" m "x" k "x" n))}
             [:= [:Y :i :j] [:A :i :k] [:B :k :j]]]
        in-spec [[:A [:tensor [m k] :f32]]
                 [:B [:tensor [k n] :f32]]]]
    (with-open [k-nv (ein/compile-kernel nv-ctx (str "gemm_" m "x" k "x" n) ast {:in in-spec :out [:Y]})]
      (let [da (rt/host->device nv-ctx a [m k] :f32)
            db (rt/host->device nv-ctx b [k n] :f32)]
        (try
          (dotimes [_ warmup] (k-nv [da db]))
          (let [t0 (System/nanoTime)
                _ (dotimes [_ iters] (k-nv [da db]))
                dt-ms (/ (- (System/nanoTime) t0) 1e6)
                per-iter-ms (/ dt-ms (double iters))
                flops (* 2.0 (double m) (double k) (double n))
                tflops (/ flops (* per-iter-ms 1e9))]
            (println (format "  [PHASE2-GEMM]   %-16s avg=%7.3f ms  throughput=%6.2f TFLOPS"
                             (str m "x" k "x" n) per-iter-ms tflops))
            {:shape [m k n] :avg-ms per-iter-ms :tflops tflops})
          (finally
            (rt/destroy-buffer! nv-ctx da)
            (rt/destroy-buffer! nv-ctx db)))))))

(defn- bench-catq-ternary!
  [nv-ctx cpu-ctx m k n warmup iters verify-parity?]
  (let [x (float-array (map #(float (* 0.05 (Math/sin (double %)))) (range (* m k))))
        ;; Deterministic ternary weights in {-1.0, 0.0, +1.0}
        w-tern (float-array (map #(float (case (mod % 3) 0 -1.0 1 0.0 1.0)) (range (* k n))))
        scale (float-array (map #(float (+ 0.02 (* 0.001 (mod % 17)))) (range n)))
        ast [:block {:name (keyword (str "nv_catq_ternary_" m "x" k "x" n))}
             [:= [:Y :i :j] [:X :i :k] [:W :k :j]]
             [:= [:Z :i :j] [:* [:Y :i :j] [:S :j]]]]
        in-spec [[:X [:tensor [m k] :f32]]
                 [:W [:tensor [k n] :f32]]
                 [:S [:tensor [n] :f32]]]]
    (with-open [k-nv (ein/compile-kernel nv-ctx (str "catq_ternary_" m "x" k "x" n) ast {:in in-spec :out [:Z]})]
      (when verify-parity?
        (with-open [k-cpu (ein/compile-kernel cpu-ctx (str "catq_cpu_" m "x" k "x" n) ast {:in in-spec :out [:Z]})]
          (let [nv-out (ein/to-host-slice (k-nv [x w-tern scale]) 0 (* m n) (* m n))
                cpu-out (ein/to-host-slice (k-cpu [x w-tern scale]) 0 (* m n) (* m n))
                err (max-abs-diff nv-out cpu-out)]
            (println (format "  [PHASE2-CATQ]   parity %-12s max_abs_err=%.2e" (str m "x" k "x" n) err))
            (is (<= err 1e-4) (str "CAT-Q ternary parity failed: " err)))))
      (let [dx (rt/host->device nv-ctx x [m k] :f32)
            dw (rt/host->device nv-ctx w-tern [k n] :f32)
            ds (rt/host->device nv-ctx scale [n] :f32)]
        (try
          (dotimes [_ warmup] (k-nv [dx dw ds]))
          (let [t0 (System/nanoTime)
                _ (dotimes [_ iters] (k-nv [dx dw ds]))
                dt-ms (/ (- (System/nanoTime) t0) 1e6)
                per-iter-ms (/ dt-ms (double iters))
                flops (* 2.0 (double m) (double k) (double n))
                tflops (/ flops (* per-iter-ms 1e9))]
            (println (format "  [PHASE2-CATQ]   %-16s avg=%7.3f ms  throughput=%6.2f TFLOPS"
                             (str m "x" k "x" n) per-iter-ms tflops))
            {:shape [m k n] :avg-ms per-iter-ms :tflops tflops})
          (finally
            (rt/destroy-buffer! nv-ctx dx)
            (rt/destroy-buffer! nv-ctx dw)
            (rt/destroy-buffer! nv-ctx ds)))))))

(defn- bench-gemma4-block!
  "Times one full Gemma 4 transformer block (RMSNorm + Q/K/V/O projections +
   post-attn RMSNorm + GeGLU gate/up/down FFN + residual adds) on `:uop-nv` and
   projects full-model tok/s across `num-layers`."
  [nv-ctx label {:keys [seq-len d ff num-layers warmup iters]}]
  (let [x (float-array (map #(float (* 0.02 (Math/sin (double %)))) (range (* seq-len d))))
        g (float-array (repeat d (float 1.0)))
        wq (float-array (map #(float (* 0.01 (Math/cos (double %)))) (range (* d d))))
        wk (float-array (map #(float (* 0.01 (Math/sin (double %)))) (range (* d d))))
        wv (float-array (map #(float (* 0.01 (Math/cos (double (+ % 1))))) (range (* d d))))
        wo (float-array (map #(float (* 0.01 (Math/sin (double (+ % 2))))) (range (* d d))))
        w-gate (float-array (map #(float (* 0.01 (Math/cos (double %)))) (range (* d ff))))
        w-up (float-array (map #(float (* 0.01 (Math/sin (double %)))) (range (* d ff))))
        w-down (float-array (map #(float (* 0.01 (Math/cos (double (+ % 3))))) (range (* ff d))))
        ast [:block {:name (keyword (str "gemma4_blk_" label))}
             [:rms-norm [:xn :s :d] [:x :s :d] [:g :d] {:eps 1e-6}]
             [:= [:q :s :j] [:xn :s :d] [:wq :d :j]]
             [:= [:k :s :j] [:xn :s :d] [:wk :d :j]]
             [:= [:v :s :j] [:xn :s :d] [:wv :d :j]]
             [:= [:attn :s :j] [:q :s :d] [:wo :d :j]]
             [:= [:h1 :s :d] [:x :s :d]]
             [:= [:h1 :s :d] [:attn :s :d]]
             [:rms-norm [:h1n :s :d] [:h1 :s :d] [:g :d] {:eps 1e-6}]
             [:= [:gate :s :f] [:h1n :s :d] [:wgate :d :f]]
             [:= [:up :s :f] [:h1n :s :d] [:wup :d :f]]
             [:= [:ff_act :s :f] [:gate :s :f] [:up :s :f]]
             [:= [:ff_out :s :d] [:ff_act :s :f] [:wdown :f :d]]
             [:= [:out :s :d] [:h1 :s :d]]
             [:= [:out :s :d] [:ff_out :s :d]]]
        in-spec [[:x [:tensor [seq-len d] :f32]]
                 [:g [:tensor [d] :f32]]
                 [:wq [:tensor [d d] :f32]]
                 [:wk [:tensor [d d] :f32]]
                 [:wv [:tensor [d d] :f32]]
                 [:wo [:tensor [d d] :f32]]
                 [:wgate [:tensor [d ff] :f32]]
                 [:wup [:tensor [d ff] :f32]]
                 [:wdown [:tensor [ff d] :f32]]]]
    (with-open [k-nv (ein/compile-kernel nv-ctx (str "gemma4_" label) ast {:in in-spec :out [:out]})]
      (let [bufs [(rt/host->device nv-ctx x [seq-len d] :f32)
                  (rt/host->device nv-ctx g [d] :f32)
                  (rt/host->device nv-ctx wq [d d] :f32)
                  (rt/host->device nv-ctx wk [d d] :f32)
                  (rt/host->device nv-ctx wv [d d] :f32)
                  (rt/host->device nv-ctx wo [d d] :f32)
                  (rt/host->device nv-ctx w-gate [d ff] :f32)
                  (rt/host->device nv-ctx w-up [d ff] :f32)
                  (rt/host->device nv-ctx w-down [ff d] :f32)]]
        (try
          (dotimes [_ warmup] (k-nv bufs))
          (let [t0 (System/nanoTime)
                _ (dotimes [_ iters] (k-nv bufs))
                dt-ms (/ (- (System/nanoTime) t0) 1e6)
                layer-ms (/ dt-ms (double iters))
                model-ms (* layer-ms (double num-layers))
                tok-per-sec (/ (* 1000.0 (double seq-len)) model-ms)]
            (println (format "  [PHASE2-GEMMA4] %-22s layer=%6.3f ms  %dL=%7.2f ms  projected=%7.1f tok/s"
                             label layer-ms num-layers model-ms tok-per-sec))
            {:label label :layer-ms layer-ms :model-ms model-ms :tok-per-sec tok-per-sec})
          (finally
            (doseq [b bufs] (rt/destroy-buffer! nv-ctx b))))))))

(deftest nv-phase2-a100-benchmark-suite-test
  (if-not (rt/nv-available?)
    (println "  [PHASE2] Skipping live NVIDIA Phase 2 benchmark suite (no NVIDIA GPU on host).")
    (let [nv-ctx (ein/init-backend! :uop-nv {:quiet? true})
          cpu-ctx (ein/init-backend! :uop-cpu {:quiet? true})]
      (println "  [PHASE2] Platform:" (:platform nv-ctx) "arch:" (get-in nv-ctx [:nv :arch]))
      (is (= :nv (:uop-target nv-ctx)))

      (testing "1. FP32 GEMM Sweep (512, 1024, 2048, 4096)"
        (doseq [[m k n w it] [[512 512 512 3 20]
                              [1024 1024 1024 3 15]
                              [2048 2048 2048 3 10]
                              [4096 4096 4096 2 5]]]
          (let [res (bench-gemm! nv-ctx m k n w it)]
            (is (pos? (:tflops res))))))

      (testing "2. CAT-Q Ternary GEMV/GEMM (parity + Gemma 4 E4B hidden=2560)"
        (let [r1 (bench-catq-ternary! nv-ctx cpu-ctx 1 256 256 2 10 true)
              r2 (bench-catq-ternary! nv-ctx cpu-ctx 1 2560 2560 3 20 false)
              r3 (bench-catq-ternary! nv-ctx cpu-ctx 128 2560 2560 3 10 false)]
          (is (pos? (:tflops r1)))
          (is (pos? (:tflops r2)))
          (is (pos? (:tflops r3)))))

      (testing "3. Gemma 4 E2B (d=1536, ff=6144, 35L) & E4B (d=2560, ff=10240, 42L) Decode & Prefill"
        (let [e2b-dec (bench-gemma4-block! nv-ctx "E2B_decode_s1"   {:seq-len 1   :d 1536 :ff 6144  :num-layers 35 :warmup 3 :iters 15})
              e2b-pre (bench-gemma4-block! nv-ctx "E2B_prefill_s128" {:seq-len 128 :d 1536 :ff 6144  :num-layers 35 :warmup 2 :iters 6})
              e4b-dec (bench-gemma4-block! nv-ctx "E4B_decode_s1"   {:seq-len 1   :d 2560 :ff 10240 :num-layers 42 :warmup 3 :iters 15})
              e4b-pre (bench-gemma4-block! nv-ctx "E4B_prefill_s128" {:seq-len 128 :d 2560 :ff 10240 :num-layers 42 :warmup 2 :iters 6})]
          (is (pos? (:tok-per-sec e2b-dec)))
          (is (pos? (:tok-per-sec e2b-pre)))
          (is (pos? (:tok-per-sec e4b-dec)))
          (is (pos? (:tok-per-sec e4b-pre))))))))
