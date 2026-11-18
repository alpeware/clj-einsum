(ns einsum.uop.render-test
  "Generative property and unit tests for Phase 4: Declarative OptOps (`opt.clj`) and C99 / HIP C++ Source Renderer (`render.clj`)."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.models.gpt2 :as gpt2]
            [einsum.models.smollm :as smollm]
            [einsum.uop.core :as uop]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.rangeify :as rangeify]
            [einsum.uop.render :as render]
            [einsum.uop.runtime :as uop-rt]
            [einsum.uop.schedule :as schedule]))

(deftest test-opt-and-render-c99-and-hip-kernels
  (testing "OptOps scheduler and C99/HIP/Intel OpenCL renderer emit syntactically valid C99, HIP C++, and OpenCL C kernel sources"
    (let [invars [[:A [:tensor [4 16] :f32]]
                  [:B [:tensor [16 8] :f32]]]
          ast [:= [:C :i :j] [:A :i :k] [:B :k :j]]
          uop-graph (uop-lower/ast->uop-graph "mm_render" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          opt-intel-k0 (opt/optimize-kernel k0 {:target :intel})
          c99-prog (render/render-kernel opt-k0 {:target :cpu})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          intel-prog (render/render-kernel opt-intel-k0 {:target :intel})]
      (is (string? (:source c99-prog)))
      (is (str/includes? (:source c99-prog) "void "))
      (is (str/includes? (:source c99-prog) "for (int "))
      (is (string? (:source hip-prog)))
      (is (str/includes? (:source hip-prog) "extern \"C\" __global__ void "))
      (is (str/includes? (:source hip-prog) "blockIdx.x"))
      (is (str/includes? (:source hip-prog) "threadIdx.x"))
      (is (vector? (:global-size hip-prog)))
      (is (vector? (:local-size hip-prog)))
      (is (= :intel (:target intel-prog)))
      (is (string? (:source intel-prog)))
      (is (str/includes? (:source intel-prog) "__kernel void "))
      (is (str/includes? (:source intel-prog) "__global float* restrict buf_0"))
      (is (str/includes? (:source intel-prog) "get_group_id(0)"))
      (is (str/includes? (:source intel-prog) "get_local_id(0)"))
      (is (not (str/includes? (:source intel-prog) "__builtin_amdgcn_wmma")))
      (is (vector? (:global-size intel-prog)))
      (is (vector? (:local-size intel-prog))))))

(defspec prop-render-intel-opencl-kernel-invariants
  35
  (prop/for-all [m (gen/choose 1 16)
                 k (gen/choose 1 64)
                 n (gen/choose 1 16)
                 dt (gen/elements [:f32 :bf16])]
                (let [invars [[:A [:tensor [m k] dt]]
                              [:B [:tensor [k n] dt]]]
                      ast [:= [:C :i :j] [:A :i :k] [:B :k :j]]
                      uop-graph (uop-lower/ast->uop-graph "mm_intel_prop" invars ast [:C])
                      sched (schedule/schedule-graph uop-graph)
                      k0 (first (:kernels sched))
                      opt-k0 (opt/optimize-kernel k0 {:target :intel})
                      intel-prog (render/render-kernel opt-k0 {:target :intel})
                      src (:source intel-prog)]
                  (and (= :intel (:target intel-prog))
                       (string? src)
                       (str/includes? src "__kernel void ")
                       (str/includes? src "__global ")
                       (not (str/includes? src "extern \"C\" __global__"))
                       (not (str/includes? src "__builtin_amdgcn_wmma"))
                       (= 3 (count (:global-size intel-prog)))
                       (= 3 (count (:local-size intel-prog)))))))

(defspec prop-opt-preserves-rangeified-kernel-semantics
  40
  (prop/for-all [m (gen/choose 1 8)
                 k (gen/choose 1 16)
                 n (gen/choose 1 8)]
                (let [a-data (float-array (repeatedly (* m k) #(- (rand 2.0) 1.0)))
                      b-data (float-array (repeatedly (* k n) #(- (rand 2.0) 1.0)))
                      p0 (uop/uop-param 0 :f32 [m k])
                      p1 (uop/uop-param 1 :f32 [k n])
                      e0 (uop/uop-expand (uop/uop-reshape p0 [m 1 k]) [m n k])
                      e1 (-> p1
                             (uop/uop-permute [1 0])
                             (uop/uop-reshape [1 n k])
                             (uop/uop-expand [m n k]))
                      prod (uop/uop-alu :uop/mul e0 e1)
                      red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [m n])
                      rk (rangeify/rangeify-kernel red {:out-slot 2})
                      opt-rk (:rangeified (opt/optimize-kernel {:name "k_test" :rangeified rk} {:target :rocm}))
                      raw-out ^floats (rangeify/eval-rangeified-kernel rk {0 a-data 1 b-data})
                      opt-out ^floats (rangeify/eval-rangeified-kernel opt-rk {0 a-data 1 b-data})]
                  (and (= (alength raw-out) (alength opt-out))
                       (every? true?
                               (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-5))
                                    (seq raw-out)
                                    (seq opt-out)))))))

(deftest test-render-all-gpt2-and-smollm-kernels
  (testing "All scheduled kernels for GPT-2 and SmolLM render cleanly to both C99 and HIP C++"
    (let [max-seq-len 8
          gpt2-ast (gpt2/gpt2-model-ast {:num-layers 1 :max-seq-len max-seq-len})
          gpt2-invars [[:x [:tensor [1 max-seq-len] :i32]]
                       [:pos_ids [:tensor [1 max-seq-len] :i32]]
                       [:wte [:tensor [64 768] :f32]]
                       [:wpe [:tensor [16 768] :f32]]
                       [:ln_f_g [:tensor [768] :f32]]
                       [:ln_f_b [:tensor [768] :f32]]
                       [:ln1_g_0 [:tensor [768] :f32]]
                       [:ln1_b_0 [:tensor [768] :f32]]
                       [:attn_w_0 [:tensor [768 2304] :f32]]
                       [:attn_b_0 [:tensor [2304] :f32]]
                       [:proj_w_0 [:tensor [768 768] :f32]]
                       [:proj_b_0 [:tensor [768] :f32]]
                       [:ln2_g_0 [:tensor [768] :f32]]
                       [:ln2_b_0 [:tensor [768] :f32]]
                       [:mlp_fc_w_0 [:tensor [768 3072] :f32]]
                       [:mlp_fc_b_0 [:tensor [3072] :f32]]
                       [:mlp_proj_w_0 [:tensor [3072 768] :f32]]
                       [:mlp_proj_b_0 [:tensor [768] :f32]]]
          gpt2-sched (schedule/schedule-graph (uop-lower/ast->uop-graph "gpt2_1l" gpt2-invars gpt2-ast [:logits]))
          smollm-ast (smollm/smollm-model-ast {:num-layers 1 :max-seq-len max-seq-len})
          smollm-invars [[:x [:tensor [1 max-seq-len] :i32]]
                         [:embed_tokens [:tensor [64 576] :f32]]
                         [:final_norm_w [:tensor [576] :f32]]
                         [:lm_head_w [:tensor [64 576] :f32]]
                         [:input_ln_w_0 [:tensor [576] :f32]]
                         [:q_w_0 [:tensor [576 576] :f32]]
                         [:k_w_0 [:tensor [192 576] :f32]]
                         [:v_w_0 [:tensor [192 576] :f32]]
                         [:o_w_0 [:tensor [576 576] :f32]]
                         [:post_attn_ln_w_0 [:tensor [576] :f32]]
                         [:gate_w_0 [:tensor [1536 576] :f32]]
                         [:up_w_0 [:tensor [1536 576] :f32]]
                         [:down_w_0 [:tensor [576 1536] :f32]]]
          smollm-sched (schedule/schedule-graph (uop-lower/ast->uop-graph "smollm_1l" smollm-invars smollm-ast [:logits]))]
      (doseq [k (concat (:kernels gpt2-sched) (:kernels smollm-sched))]
        (let [opt-k (opt/optimize-kernel k {:target :rocm})
              c99 (render/render-kernel opt-k {:target :cpu})
              hip (render/render-kernel opt-k {:target :rocm})]
          (is (not (str/blank? (:source c99))))
          (is (not (str/blank? (:source hip))))
          (is (seq (:buffer-slots c99)))
          (is (= (:buffer-slots c99) (:buffer-slots hip))))))))

(deftest test-render-bf16-storage-and-bitcast-helpers
  (testing "Kernel with bf16 storage emits unsigned short pointers and bf16 bitcast helper calls"
    (let [invars [[:A [:tensor [4 16] :f32]]
                  [:B [:tensor [16 8] :bf16]]]
          ast [:= [:C :i :j] [:A :i :k] [:B :k :j]]
          uop-graph (uop-lower/ast->uop-graph "mm_bf16" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          c99-prog (render/render-kernel opt-k0 {:target :cpu})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})]
      ;; Param 2 (:B) has dtype :bf16 -> declared as const unsigned short* __restrict__ buf_2
      (is (str/includes? (:source c99-prog) "const unsigned short* __restrict__ buf_2"))
      (is (str/includes? (:source hip-prog) "const unsigned short* __restrict__ buf_2"))
      ;; Headers declare bitcast functions
      (is (str/includes? (:source c99-prog) "bf16_to_f32"))
      (is (str/includes? (:source hip-prog) "bf16_to_f32"))
      ;; Kernel body calls bf16_to_f32
      (is (str/includes? (:source c99-prog) "bf16_to_f32("))
      (is (str/includes? (:source hip-prog) "bf16_to_f32(")))))

(defspec prop-bf16-bitcast-roundtrip
  50
  (prop/for-all [f (gen/fmap (fn [[s exp mant]]
                               (let [sign (if (pos? (int s)) 1.0 -1.0)
                                     v (* sign (Math/pow 2.0 (double exp)) (+ 1.0 (/ (double mant) 128.0)))]
                                 (float v)))
                             (gen/tuple (gen/choose -1 1) (gen/choose -10 10) (gen/choose 0 127)))]
                (let [bits (Float/floatToIntBits f)
                      bf16-short (short (bit-shift-right bits 16))
                      f-back (Float/intBitsToFloat (unchecked-int (bit-shift-left (bit-and (int bf16-short) 0xffff) 16)))]
                  (or (zero? (Float/compare f f-back))
                      (< (Math/abs (- (double f) (double f-back))) (* (Math/abs (double f)) 0.01))))))

(deftest test-render-2d-prefill-gemm
  (testing "2D prefill GEMM kernel renders 2D grid and token/channel coordinate bindings for short-batch"
    (let [invars [[:A [:tensor [1 4 128] :f32]]
                  [:B [:tensor [256 128] :f32]]]
          ast [:= [:C :b :p :d] [:A :b :p :k] [:B :d :k]]
          uop-graph (uop-lower/ast->uop-graph "prefill_gemm" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})]
      (is (string? (:source hip-prog)))
      (is (true? (:has-group? opt-k0)))
      (is (vector? (:global-size hip-prog)))
      (is (vector? (:local-size hip-prog)))
      ;; When 2D short-batch prefill GEMM is active, local-size has group-size along K and local-rows along N
      (is (= 64 (first (:local-size hip-prog))))
      (is (= 4 (second (:local-size hip-prog))))
      ;; Source must contain shared memory LDS declaration and synchronization
      (is (str/includes? (:source hip-prog) "__shared__"))
      (is (str/includes? (:source hip-prog) "__syncthreads()")))))

(deftest test-render-2d-tiled-gemm
  (testing "2D tiled GEMM kernel (M >= 16, N >= 16) renders 16x16 local geometry, direct token/channel coordinates, and WMMA intrinsic header"
    (let [invars [[:A [:tensor [1 16 128] :f32]]
                  [:B [:tensor [256 128] :f32]]]
          ast [:= [:C :b :p :d] [:A :b :p :k] [:B :d :k]]
          uop-graph (uop-lower/ast->uop-graph "tiled_gemm" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})]
      (is (string? (:source hip-prog)))
      (is (true? (:gemm-2d? opt-k0)))
      (is (false? (:has-group? opt-k0)))
      (is (= [16 16 1] (:local-size hip-prog)))
      (is (= [16 1 1] (:global-size hip-prog)))
      ;; Direct coordinate bindings (zero div/mod in kernel preamble)
      (is (str/includes? (:source hip-prog) "int r_token = (int)(blockIdx.y * 16 + threadIdx.y);"))
      (is (str/includes? (:source hip-prog) "int r_channel = (int)(blockIdx.x * 16 + threadIdx.x);"))
      (is (str/includes? (:source hip-prog) "if (r_token >= 16 || r_channel >= 256) return;"))
      ;; WMMA intrinsic in ROCm header
      (is (str/includes? (:source hip-prog) "rdna3_wmma_bf16_16x16x16"))
      ;; Zero LDS overhead
      (is (not (str/includes? (:source hip-prog) "__syncthreads()"))))))

(defspec prop-2d-tiled-gemm-invariants
  30
  (prop/for-all [m (gen/choose 16 32)
                 k (gen/choose 16 32)
                 n (gen/choose 16 32)]
                (let [p0 (uop/uop-param 0 :f32 [m k])
                      p1 (uop/uop-param 1 :f32 [k n])
                      e0 (uop/uop-expand (uop/uop-reshape p0 [m 1 k]) [m n k])
                      e1 (-> p1
                             (uop/uop-permute [1 0])
                             (uop/uop-reshape [1 n k])
                             (uop/uop-expand [m n k]))
                      prod (uop/uop-alu :uop/mul e0 e1)
                      red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [m n])
                      rk (rangeify/rangeify-kernel red {:out-slot 2})
                      opt-k (opt/optimize-kernel {:name "k_gemm2d" :rangeified rk} {:target :rocm})
                      hip-prog (render/render-kernel opt-k {:target :rocm})]
                  (and (true? (:gemm-2d? opt-k))
                       (= [16 16 1] (:local-size hip-prog))
                       (or (str/includes? (:source hip-prog) "int r_token = (int)(blockIdx.y * 16 + threadIdx.y);")
                           (str/includes? (:source hip-prog) "r_token_base"))
                       (or (str/includes? (:source hip-prog) "int r_channel = (int)(blockIdx.x * 16 + threadIdx.x);")
                           (str/includes? (:source hip-prog) "raw_channel"))))))

(deftest test-render-multi-row-upcast-prefill-gemm
  (testing "Multi-row register-upcast prefill GEMM emits tile-m accumulators, hoisted weights, and workgroup store"
    (let [invars [[:A [:tensor [1 32 256] :bf16]]
                  [:B [:tensor [32 256] :bf16]]]
          ast [:= [:C :b :p :d] [:A :b :p :k] [:B :d :k]]
          uop-graph (uop-lower/ast->uop-graph "prefill_upcast_gemm" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          src (:source hip-prog)]
      (is (true? (:gemm-2d? opt-k0)))
      (is (= 2 (:tile-m opt-k0)))
      (is (= [16 16 1] (:local-size hip-prog)))
      (is (= [2 1 1] (:global-size hip-prog)))
      (is (str/includes? src "__shared__ float s_W[16][17];"))
      (is (str/includes? src "__shared__ float s_X[2][16][17];"))
      (is (str/includes? src "s_W[threadIdx.y][threadIdx.x]"))
      (is (str/includes? src "s_W[threadIdx.x][k_sub]"))
      (is (str/includes? src "r_token_base"))
      (is (str/includes? src "r_tok_0"))
      (is (str/includes? src "r_tok_1"))
      (is (str/includes? src "acc_1_0"))
      (is (str/includes? src "acc_1_1"))
      (let [loop-idx (.indexOf src "for (int rk_")
            idx-buf2 (.indexOf src "buf_2" loop-idx)
            idx-buf1 (.indexOf src "buf_1" loop-idx)]
        (is (pos? idx-buf2))
        (is (pos? idx-buf1))
        (is (< idx-buf2 idx-buf1))))))

(deftest test-multi-row-rmsnorm-routing
  (testing "3D and 4D multi-row RMSNorm sum-sq reductions route to :gemma4-gemv (group 64, local-rows 4)"
    (let [ke-3d {:name "rmsnorm_3d" :rangeified {:out-shape [1 16 1] :out-size 16 :red-shape [256]}}
          opt-3d (opt/optimize-kernel ke-3d {:target :rocm})

          ke-4d {:name "rmsnorm_4d" :rangeified {:out-shape [1 16 8 1] :out-size 128 :red-shape [256]}}
          opt-4d (opt/optimize-kernel ke-4d {:target :rocm})]
      (is (true? (:has-group? opt-3d)))
      (is (= 4 (:local-rows opt-3d)))
      (is (= [64 4 1] (:local-size opt-3d)))
      (is (not (:gemm-2d? opt-3d)))

      (is (true? (:has-group? opt-4d)))
      (is (= 4 (:local-rows opt-4d)))
      (is (= [64 4 1] (:local-size opt-4d)))
      (is (not (:gemm-2d? opt-4d))))))

(defspec prop-multi-row-upcast-prefill-gemm-hip-structure
  25
  (prop/for-all [s (gen/choose 24 80)
                 n (gen/elements [16 32 64])]
                (let [k 256
                      p0 (uop/uop-param 0 :f32 [s k])
                      p1 (uop/uop-param 1 :f32 [k n])
                      e0 (uop/uop-expand (uop/uop-reshape p0 [s 1 k]) [s n k])
                      e1 (-> p1
                             (uop/uop-permute [1 0])
                             (uop/uop-reshape [1 n k])
                             (uop/uop-expand [s n k]))
                      prod (uop/uop-alu :uop/mul e0 e1)
                      red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [s n])
                      rk (rangeify/rangeify-kernel red {:out-slot 2})
                      opt-k (opt/optimize-kernel {:name "k_prefill_upcast" :rangeified rk} {:target :rocm})
                      hip-prog (render/render-kernel opt-k {:target :rocm})
                      tile-m (long (or (:tile-m opt-k) 1))
                      block-m (* 16 tile-m)
                      block-n (if (>= n 64) 64 16)
                      expected-grid-n (max 1 (long (quot (+ n block-n -1) block-n)))
                      expected-grid-m (max 1 (long (quot (+ s block-m -1) block-m)))]
                  (and (> tile-m 1)
                       (true? (:gemm-2d? opt-k))
                       (= [16 16 1] (:local-size hip-prog))
                       (= [expected-grid-n expected-grid-m 1] (:global-size hip-prog))
                       (str/includes? (:source hip-prog) "r_token_base")))))

(defn- reference-fused-rms-matmul
  "Computes reference fused RMSNorm scale + matmul:
   out[i, j] = (1 / sqrt(s[i] + 1e-5)) * sum_k (A[i, k] * B[k, j])"
  [^floats a ^floats b ^floats s m k n]
  (let [c (float-array (* m n))]
    (dotimes [i m]
      (let [rstd (float (/ 1.0 (Math/sqrt (+ (double (aget s i)) 1e-5))))]
        (dotimes [j n]
          (let [acc (atom 0.0)]
            (dotimes [kk k]
              (let [va (aget a (+ (* i k) kk))
                    vb (aget b (+ (* kk n) j))]
                (swap! acc + (* va rstd vb))))
            (aset c (+ (* i n) j) (float @acc))))))
    c))

(deftest test-fused-rmsnorm-matmul-hoisting
  (testing "Fused RMSNorm + matmul hoists sqrtf and (1.0f / before the reduction loop in HIP C++ source"
    (let [m 32 k 64 n 32
          p0 (uop/uop-param 0 :f32 [m k])
          p1 (uop/uop-param 1 :f32 [k n])
          p2 (uop/uop-param 2 :f32 [m 1])
          e0 (uop/uop-expand (uop/uop-reshape p0 [m 1 k]) [m n k])
          e1 (-> p1
                 (uop/uop-permute [1 0])
                 (uop/uop-reshape [1 n k])
                 (uop/uop-expand [m n k]))
          eps-const (uop/uop-const :f32 1e-5 [m 1])
          var-eps (uop/uop-alu :uop/add p2 eps-const)
          rstd (uop/uop-alu :uop/recip (uop/uop-alu :uop/sqrt var-eps))
          rstd-bcast (uop/uop-expand (uop/uop-reshape rstd [m 1 1]) [m n k])
          normed (uop/uop-alu :uop/mul e0 rstd-bcast)
          prod (uop/uop-alu :uop/mul normed e1)
          red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [m n])
          rk (rangeify/rangeify-kernel red {:out-slot 3})
          opt-k (opt/optimize-kernel {:name "k_fused_rmsnorm_matmul" :rangeified rk} {:target :rocm})
          hip-prog (render/render-kernel opt-k {:target :rocm})
          src (:source hip-prog)
          loop-idx (.indexOf src "for (int rk_")
          idx-sqrt (.indexOf src "sqrtf")
          idx-recip (.indexOf src "(1.0f /")]
      (is (pos? loop-idx))
      (is (pos? idx-sqrt))
      (is (pos? idx-recip))
      (is (< idx-sqrt loop-idx))
      (is (< idx-recip loop-idx)))))

(defspec prop-fused-rmsnorm-matmul-evaluation-parity
  25
  (prop/for-all [m (gen/choose 1 16)
                 k (gen/choose 2 32)
                 n (gen/choose 1 16)]
                (let [a-data (float-array (repeatedly (* m k) #(- (rand 2.0) 1.0)))
                      b-data (float-array (repeatedly (* k n) #(- (rand 2.0) 1.0)))
                      s-data (float-array (repeatedly m #(+ 0.1 (rand 2.0))))
                      p0 (uop/uop-param 0 :f32 [m k])
                      p1 (uop/uop-param 1 :f32 [k n])
                      p2 (uop/uop-param 2 :f32 [m 1])
                      e0 (uop/uop-expand (uop/uop-reshape p0 [m 1 k]) [m n k])
                      e1 (-> p1
                             (uop/uop-permute [1 0])
                             (uop/uop-reshape [1 n k])
                             (uop/uop-expand [m n k]))
                      eps-const (uop/uop-const :f32 1e-5 [m 1])
                      var-eps (uop/uop-alu :uop/add p2 eps-const)
                      rstd (uop/uop-alu :uop/recip (uop/uop-alu :uop/sqrt var-eps))
                      rstd-bcast (uop/uop-expand (uop/uop-reshape rstd [m 1 1]) [m n k])
                      normed (uop/uop-alu :uop/mul e0 rstd-bcast)
                      prod (uop/uop-alu :uop/mul normed e1)
                      red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [m n])
                      rk (rangeify/rangeify-kernel red {:out-slot 3})
                      opt-k (opt/optimize-kernel {:name "k_fused_rmsnorm_matmul" :rangeified rk} {:target :rocm})
                      opt-rk (:rangeified opt-k)
                      hip-prog (render/render-kernel opt-k {:target :rocm})
                      src (:source hip-prog)
                      loop-idx (.indexOf src "for (int rk_")
                      idx-sqrt (.indexOf src "sqrtf")
                      idx-recip (.indexOf src "(1.0f /")
                      ref-out (reference-fused-rms-matmul a-data b-data s-data m k n)
                      raw-out ^floats (rangeify/eval-rangeified-kernel rk {0 a-data 1 b-data 2 s-data})
                      opt-out ^floats (rangeify/eval-rangeified-kernel opt-rk {0 a-data 1 b-data 2 s-data})]
                  (and (pos? loop-idx)
                       (pos? idx-sqrt)
                       (pos? idx-recip)
                       (< idx-sqrt loop-idx)
                       (< idx-recip loop-idx)
                       (= (alength raw-out) (alength opt-out))
                       (every? true?
                               (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-4))
                                    (seq raw-out)
                                    (seq opt-out)))
                       (every? true?
                               (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-4))
                                    (seq opt-out)
                                    (seq ref-out)))))))

(deftest test-4d-batched-attention-gemm-tiling
  (testing "4D batched attention GEMM routes to 2D GEMM tiling, decomposes r_head and r_token without inner div/mod, and hoists invariant K load"
    (let [b 1 h 8 s 32 n 48 k 64
          q (uop/uop-param 0 :bf16 [b h s k])
          k-param (uop/uop-param 1 :bf16 [b n 1 k])
          e-q (-> q
                  (uop/uop-cast :f32)
                  (uop/uop-reshape [b h s 1 k])
                  (uop/uop-expand [b h s n k]))
          e-k (-> k-param
                  (uop/uop-cast :f32)
                  (uop/uop-reshape [1 1 1 n k])
                  (uop/uop-expand [b h s n k]))
          prod (uop/uop-alu :uop/mul e-q e-k)
          red (uop/uop-reduce prod :add [4] false)
          rk (rangeify/rangeify-kernel red {:out-slot 2})
          opt-k (opt/optimize-kernel {:name "k_batched_attn" :rangeified rk} {:target :rocm})
          hip (render/render-kernel opt-k {:target :rocm})
          src (:source hip)
          loop-idx (.indexOf src "for (int rk_")
          inner-src (if (pos? loop-idx) (subs src loop-idx) "")]
      (is (true? (:gemm-2d? opt-k)))
      (is (= [16 16 1] (:local-size hip)))
      (is (= 2 (:tile-m opt-k)))
      (is (= [3 8 1] (:global-size hip)))
      (is (str/includes? src "__shared__ float s_W[16][17];"))
      (is (str/includes? src "__shared__ float s_X[2][16][17];"))
      (is (str/includes? src "s_W[threadIdx.y][threadIdx.x]"))
      (is (str/includes? src "s_W[threadIdx.x][k_sub]"))
      (is (str/includes? src "int r_head = (int)(blockIdx.y / 1);"))
      (is (str/includes? src "int block_token_base = (int)((blockIdx.y % 1) * 32);"))
      (is (str/includes? src "int raw_token_base = block_token_base + (int)threadIdx.y;"))
      (is (let [k-idx (.indexOf src "buf_2[" loop-idx)
                q-idx (.indexOf src "buf_1[" loop-idx)]
            (and (pos? k-idx) (pos? q-idx) (< k-idx q-idx))))
      (is (not (str/includes? inner-src "/ 32")))
      (is (not (str/includes? inner-src "% 32"))))))

(defspec prop-4d-batched-attention-gemm-tiling
  20
  (prop/for-all [h (gen/choose 2 4)
                 s (gen/choose 16 36)
                 n (gen/choose 16 32)
                 k (gen/choose 16 32)]
                (let [b 1
                      q-data (float-array (repeatedly (* b h s k) #(- (rand 2.0) 1.0)))
                      k-data (float-array (repeatedly (* b n 1 k) #(- (rand 2.0) 1.0)))
                      q (uop/uop-param 0 :f32 [b h s k])
                      k-param (uop/uop-param 1 :f32 [b n 1 k])
                      e-q (-> q
                              (uop/uop-reshape [b h s 1 k])
                              (uop/uop-expand [b h s n k]))
                      e-k (-> k-param
                              (uop/uop-reshape [1 1 1 n k])
                              (uop/uop-expand [b h s n k]))
                      prod (uop/uop-alu :uop/mul e-q e-k)
                      red (uop/uop-reduce prod :add [4] false)
                      rk (rangeify/rangeify-kernel red {:out-slot 2})
                      opt-k (opt/optimize-kernel {:name "k_batched_attn_gen" :rangeified rk} {:target :rocm})
                      opt-rk (:rangeified opt-k)
                      hip (render/render-kernel opt-k {:target :rocm})
                      raw-out ^floats (rangeify/eval-rangeified-kernel rk {0 q-data 1 k-data})
                      opt-out ^floats (rangeify/eval-rangeified-kernel opt-rk {0 q-data 1 k-data})
                      tile-m (:tile-m opt-k)
                      expected-tile-m (min 8 (long (quot (+ s 15) 16)))
                      expected-grid-n (max 1 (long (quot (+ n 16 -1) 16)))
                      block-m (* 16 tile-m)
                      expected-grid-q (max 1 (long (quot (+ s block-m -1) block-m)))
                      expected-grid-m (* h expected-grid-q)]
                  (and (true? (:gemm-2d? opt-k))
                       (= [16 16 1] (:local-size hip))
                       (= expected-tile-m tile-m)
                       (= [expected-grid-n expected-grid-m 1] (:global-size hip))
                       (= (alength raw-out) (alength opt-out))
                       (every? true?
                               (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-4))
                                    (seq raw-out)
                                    (seq opt-out)))))))

(deftest test-4d-gemm-with-singleton-axis-before-channel
  (testing "Output shape [1, 32, 1, 64] with a singleton axis before n-dim gets batch-heads = 1, tile-m = 2, global-size = [4 1 1]"
    (let [b 1 s 32 n 64 k 64
          x (uop/uop-param 0 :f32 [b s 1 k])
          w (uop/uop-param 1 :f32 [k n])
          e-x (-> x
                  (uop/uop-reshape [b s 1 1 k])
                  (uop/uop-expand [b s 1 n k]))
          e-w (-> w
                  (uop/uop-reshape [1 1 1 n k])
                  (uop/uop-expand [b s 1 n k]))
          prod (uop/uop-alu :uop/mul e-x e-w)
          red (uop/uop-reduce prod :add [4] false)
          rk (rangeify/rangeify-kernel red {:out-slot 2})
          opt-k (opt/optimize-kernel {:name "k_singleton_gemm" :rangeified rk} {:target :rocm})
          hip (render/render-kernel opt-k {:target :rocm})]
      (is (true? (:gemm-2d? opt-k)))
      (is (= 2 (:tile-m opt-k)))
      (is (= [4 1 1] (:global-size hip))))))

(defspec prop-lds-gemm-unaligned-parity
  20
  (prop/for-all [s (gen/choose 17 35)
                 n (gen/choose 16 35)
                 k (gen/choose 16 35)]
                (let [a-data (float-array (repeatedly (* s k) #(- (rand 2.0) 1.0)))
                      b-data (float-array (repeatedly (* k n) #(- (rand 2.0) 1.0)))
                      p0 (uop/uop-param 0 :f32 [1 s k])
                      p1 (uop/uop-param 1 :f32 [k n])
                      e0 (uop/uop-expand (uop/uop-reshape p0 [1 s 1 k]) [1 s n k])
                      e1 (-> p1
                             (uop/uop-permute [1 0])
                             (uop/uop-reshape [1 1 n k])
                             (uop/uop-expand [1 s n k]))
                      prod (uop/uop-alu :uop/mul e0 e1)
                      red (uop/uop-reshape (uop/uop-reduce prod :add [3] false) [1 s n])
                      rk (rangeify/rangeify-kernel red {:out-slot 2})
                      opt-k (opt/optimize-kernel {:name "k_lds_unaligned" :rangeified rk} {:target :rocm})
                      opt-rk (:rangeified opt-k)
                      hip-prog (render/render-kernel opt-k {:target :rocm})
                      src (:source hip-prog)
                      raw-out ^floats (rangeify/eval-rangeified-kernel rk {0 a-data 1 b-data})
                      opt-out ^floats (rangeify/eval-rangeified-kernel opt-rk {0 a-data 1 b-data})]
                  (and (true? (:gemm-2d? opt-k))
                       (= [16 16 1] (:local-size hip-prog))
                       (str/includes? src "__shared__ float s_W[16][17];")
                       (str/includes? src "s_W[threadIdx.x][k_sub]")
                       (= (alength raw-out) (alength opt-out))
                       (every? true?
                               (map (fn [x y] (< (Math/abs (- (double x) (double y))) 1e-4))
                                    (seq raw-out)
                                    (seq opt-out)))))))

(deftest test-2d-lds-gemm-tile-n-4-and-strip-minimization
  (testing "Strip-minimizing optimal-gemm-tile-m and 2D register tiling (gemm-tile-n = 4) on RDNA3"
    ;; 1. Check strip-minimization helper properties
    (is (= 1 (render/optimal-gemm-tile-m 16)))
    (is (= 2 (render/optimal-gemm-tile-m 32)))
    (is (= 4 (render/optimal-gemm-tile-m 64)))
    (is (= 8 (render/optimal-gemm-tile-m 128)))
    (is (= 5 (render/optimal-gemm-tile-m 136)))
    (is (= 7 (render/optimal-gemm-tile-m 392)))
    (is (= 7 (render/optimal-gemm-tile-m 448)))
    (is (= 8 (render/optimal-gemm-tile-m 456)))

    ;; 2. Construct 2D GEMM graph: M=136, N=256, K=256
    (let [invars [[:A [:tensor [136 256] :f32]]
                  [:B [:tensor [256 256] :f32]]]
          ast [:= [:C :p :d] [:A :p :k] [:B :d :k]]
          uop-graph (uop-lower/ast->uop-graph "gemm_2d_tile_n4" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          src (:source hip-prog)]
      ;; Verify geometry: tm=5, tn=4 -> grid = [4 2 1], local = [16 16 1]
      (is (true? (:gemm-2d? opt-k0)))
      (is (= 5 (:tile-m opt-k0)))
      (is (= [16 16 1] (:local-size hip-prog)))
      (is (= [4 2 1] (:global-size hip-prog)))

      ;; Preamble coordinates & shared memory
      (is (str/includes? src "__shared__ float s_W[4][16][17];"))
      (is (str/includes? src "__shared__ float s_X[5][16][17];"))
      (is (str/includes? src "r_channel_0"))
      (is (str/includes? src "r_channel_3"))
      (is (str/includes? src "r_channel_w_0"))
      (is (str/includes? src "r_channel_w_3"))

      ;; FMA register unrolling
      (is (str/includes? src "float w_reg_0 = s_W[0][threadIdx.x][k_sub];"))
      (is (str/includes? src "float w_reg_3 = s_W[3][threadIdx.x][k_sub];"))
      (is (str/includes? src "float x_reg_0 = s_X[0][threadIdx.y][k_sub];"))
      (is (str/includes? src "float x_reg_4 = s_X[4][threadIdx.y][k_sub];"))

      ;; 2D accumulator grid updates
      (is (str/includes? src "acc_1_0_0 +="))
      (is (str/includes? src "acc_1_4_3 +="))

      ;; 4-way output store per tm row
      (is (str/includes? src "int r_channel = r_channel_0;"))
      (is (str/includes? src "int r_channel = r_channel_3;"))
      (is (str/includes? src "buf_0[")))))

(deftest test-2d-lds-gemm-wmma-bf16-tiling
  (testing "RDNA3 Wave32 BF16 WMMA Tensor Core GEMM (tile-n = 4, wmma-m-steps = 3) on RDNA3"
    (let [invars [[:A [:tensor [136 256] :bf16]]
                  [:B [:tensor [256 256] :bf16]]]
          ast [:= [:C :p :d] [:A :p :k] [:B :d :k]]
          uop-graph (uop-lower/ast->uop-graph "gemm_2d_wmma" invars ast [:C])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          src (:source hip-prog)]
      ;; Structural assertions
      (is (true? (:gemm-2d? opt-k0)))
      (is (= 5 (:tile-m opt-k0)))
      (is (= [16 16 1] (:local-size hip-prog)))
      (is (= [4 2 1] (:global-size hip-prog)))
      (is (str/includes? src "__shared__ short s_W[4][16][18];"))
      (is (str/includes? src "__shared__ short s_X[5][16][18];"))
      (is (str/includes? src "int wmma_wave_id = (int)threadIdx.y >> 1;"))
      (is (str/includes? src "float8 acc_1_0"))
      (is (str/includes? src "float8 acc_1_2"))
      (is (str/includes? src "rdna3_wmma_bf16_16x16x16(x_frag_0, w_frag, acc_1_0)"))
      (is (str/includes? src "if (wmma_wm == 0)"))

      ;; End-to-end GPU execution test on :uop-rocm vs :uop-cpu
      (when (uop-rt/rocm-available?)
        (let [cpu-ctx (uop-rt/init-uop-context! :uop-cpu)
              rocm-ctx (uop-rt/init-uop-context! :uop-rocm)
              a-data (short-array (repeatedly (* 136 256) #(short (bit-shift-right (Float/floatToIntBits (float (- (rand 2.0) 1.0))) 16))))
              b-data (short-array (repeatedly (* 256 256) #(short (bit-shift-right (Float/floatToIntBits (float (- (rand 2.0) 1.0))) 16))))
              exec-cpu (uop-rt/compile-uop-executable cpu-ctx "gemm_2d_wmma" invars ast [:C])
              exec-rocm (uop-rt/compile-uop-executable rocm-ctx "gemm_2d_wmma" invars ast [:C])]
          (try
            (let [res-cpu (uop-rt/execute-uop-executable cpu-ctx exec-cpu [a-data b-data])
                  res-rocm (uop-rt/execute-uop-executable rocm-ctx exec-rocm [a-data b-data])
                  buf-cpu (get res-cpu :C)
                  buf-rocm (get res-rocm :C)
                  floats-cpu (uop-rt/device->host-floats cpu-ctx buf-cpu (* 136 256))
                  floats-rocm (uop-rt/device->host-floats rocm-ctx buf-rocm (* 136 256))
                  max-err (reduce max 0.0 (map (fn [x y] (Math/abs (- (double x) (double y))))
                                               (seq floats-cpu) (seq floats-rocm)))]
              (println "test-2d-lds-gemm-wmma-bf16-tiling max-err:" max-err)
              (is (< max-err 1e-2)))
            (finally
              (uop-rt/destroy-uop-executable! cpu-ctx exec-cpu)
              (uop-rt/destroy-uop-executable! rocm-ctx exec-rocm))))))))

;; -----------------------------------------------------------------------------
;; 7. Phase 7C: Fused INT4 GEMV & WMMA GEMM Hardware Parity
;; -----------------------------------------------------------------------------

(defn- f32->bf16
  [f]
  (short (bit-shift-right (Float/floatToIntBits (float f)) 16)))

(defn- bf16->f32
  [s]
  (Float/intBitsToFloat (unchecked-int (bit-shift-left (bit-and (int s) 0xffff) 16))))

(defn- reference-int4-unpack-gemm
  [^shorts x-data ^bytes w-packed ^shorts w-scale m n k group-size]
  (let [half-k (quot k 2)
        num-groups (max 1 (quot k group-size))
        out (float-array (* m n))]
    (dotimes [i m]
      (dotimes [j n]
        (let [acc (double-array 1 0.0)]
          (dotimes [col k]
            (let [byte-idx (+ (* j half-k) (quot col 2))
                  b (aget w-packed byte-idx)
                  nibble (if (even? col)
                           (bit-and (int b) 0x0F)
                           (bit-and (unsigned-bit-shift-right (bit-and (int b) 0xFF) 4) 0x0F))
                  unscaled (- (double nibble) 8.0)
                  g (quot col group-size)
                  scale-bits (aget w-scale (+ (* j num-groups) g))
                  scale-val (bf16->f32 scale-bits)
                  w-val (* unscaled scale-val)
                  x-bits (aget x-data (+ (* i k) col))
                  x-val (bf16->f32 x-bits)]
              (aset acc 0 (+ (aget acc 0) (* (double x-val) (double w-val))))))
          (aset out (+ (* i n) j) (float (aget acc 0))))))
    out))

(defspec prop-int4-unpack-gemv-and-wmma-gemm-parity
  20
  (prop/for-all [m (gen/elements [1 16])
                 n (gen/elements [16 32])]
                (let [k 128
                      group-size 128
                      x-data (short-array (repeatedly (* m k) #(f32->bf16 (- (rand 2.0) 1.0))))
                      w-packed (byte-array (repeatedly (* n 64) #(byte (- (rand-int 256) 128))))
                      w-scale (short-array (repeatedly (* n 1) #(f32->bf16 (+ 0.01 (rand 0.19)))))
                      invars [[:X [:tensor [m k] :bf16]]
                              [:W_packed [:tensor [n 64] :i8]]
                              [:W_scale [:tensor [n 1] :bf16]]]
                      ast [:steps
                           [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
                           [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
                      uop-graph (uop-lower/ast->uop-graph "prop_int4_gemv_wmma" invars ast [:Y])
                      sched (schedule/schedule-graph uop-graph)
                      cpu-ctx (uop-rt/init-uop-context! :uop-cpu)
                      exec-cpu (uop-rt/compile-uop-executable cpu-ctx "prop_int4_gemv_wmma" invars ast [:Y])]
                  (try
                    (let [res (uop-rt/execute-uop-executable cpu-ctx exec-cpu [x-data w-packed w-scale])
                          buf (get res :Y)
                          floats-cpu (uop-rt/device->host-floats cpu-ctx buf (* m n))
                          ref-floats (reference-int4-unpack-gemm x-data w-packed w-scale m n k group-size)
                          diffs (map (fn [a b] (Math/abs (- (double a) (double b))))
                                     (seq floats-cpu)
                                     (seq ref-floats))
                          max-err (reduce max 0.0 diffs)]
                      (and (== 1 (count (:kernels sched)))
                           (< max-err 1e-2)))
                    (finally
                      (uop-rt/destroy-uop-executable! cpu-ctx exec-cpu))))))

(deftest test-int4-unpack-rocm-gemv-and-wmma-gemm-parity
  (testing "Subtest A — Decode Cooperative GEMV (M = 1, N = 256, K = 256, group-size = 128)"
    (let [m 1 n 256 k 256
          invars [[:X [:tensor [1 256] :bf16]]
                  [:W_packed [:tensor [256 128] :i8]]
                  [:W_scale [:tensor [256 2] :bf16]]]
          ast [:steps
               [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
               [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
          uop-graph (uop-lower/ast->uop-graph "gemv_int4" invars ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})]
      (is (== 1 (count (:kernels sched))))
      (is (true? (:has-group? opt-k0)))
      (is (str/includes? (:source hip-prog) "(unsigned char)"))

      (when (uop-rt/rocm-available?)
        (let [cpu-ctx (uop-rt/init-uop-context! :uop-cpu)
              rocm-ctx (uop-rt/init-uop-context! :uop-rocm)
              x-data (short-array (repeatedly (* m k) #(f32->bf16 (- (rand 2.0) 1.0))))
              w-packed (byte-array (repeatedly (* n 128) #(byte (- (rand-int 256) 128))))
              w-scale (short-array (repeatedly (* n 2) #(f32->bf16 (+ 0.01 (rand 0.19)))))
              exec-cpu (uop-rt/compile-uop-executable cpu-ctx "gemv_int4" invars ast [:Y])
              exec-rocm (uop-rt/compile-uop-executable rocm-ctx "gemv_int4" invars ast [:Y])]
          (try
            (let [res-cpu (uop-rt/execute-uop-executable cpu-ctx exec-cpu [x-data w-packed w-scale])
                  res-rocm (uop-rt/execute-uop-executable rocm-ctx exec-rocm [x-data w-packed w-scale])
                  buf-cpu (get res-cpu :Y)
                  buf-rocm (get res-rocm :Y)
                  floats-cpu (uop-rt/device->host-floats cpu-ctx buf-cpu (* m n))
                  floats-rocm (uop-rt/device->host-floats rocm-ctx buf-rocm (* m n))
                  diffs (map (fn [a b] (Math/abs (- (double a) (double b))))
                             (seq floats-cpu)
                             (seq floats-rocm))
                  max-err (reduce max 0.0 diffs)]
              (println "test-int4-unpack-rocm-gemv max-err:" max-err)
              (is (< max-err 1e-2)))
            (finally
              (uop-rt/destroy-uop-executable! cpu-ctx exec-cpu)
              (uop-rt/destroy-uop-executable! rocm-ctx exec-rocm)))))))

  (testing "Subtest B — Prefill Wave32 WMMA GEMM (M = 32, N = 256, K = 256, group-size = 128)"
    (let [m 32 n 256 k 256
          invars [[:X [:tensor [32 256] :bf16]]
                  [:W_packed [:tensor [256 128] :i8]]
                  [:W_scale [:tensor [256 2] :bf16]]]
          ast [:steps
               [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
               [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
          uop-graph (uop-lower/ast->uop-graph "wmma_gemm_int4" invars ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          src (:source hip-prog)]
      (is (== 1 (count (:kernels sched))))
      (is (true? (:gemm-2d? opt-k0)))
      (is (str/includes? src "__shared__ short s_W[4][16][18];"))
      (is (str/includes? src "(unsigned char)"))
      (is (str/includes? src "rdna3_wmma_bf16_16x16x16"))

      (when (uop-rt/rocm-available?)
        (let [cpu-ctx (uop-rt/init-uop-context! :uop-cpu)
              rocm-ctx (uop-rt/init-uop-context! :uop-rocm)
              x-data (short-array (repeatedly (* m k) #(f32->bf16 (- (rand 2.0) 1.0))))
              w-packed (byte-array (repeatedly (* n 128) #(byte (- (rand-int 256) 128))))
              w-scale (short-array (repeatedly (* n 2) #(f32->bf16 (+ 0.01 (rand 0.19)))))
              exec-cpu (uop-rt/compile-uop-executable cpu-ctx "wmma_gemm_int4" invars ast [:Y])
              exec-rocm (uop-rt/compile-uop-executable rocm-ctx "wmma_gemm_int4" invars ast [:Y])]
          (try
            (let [res-cpu (uop-rt/execute-uop-executable cpu-ctx exec-cpu [x-data w-packed w-scale])
                  res-rocm (uop-rt/execute-uop-executable rocm-ctx exec-rocm [x-data w-packed w-scale])
                  buf-cpu (get res-cpu :Y)
                  buf-rocm (get res-rocm :Y)
                  floats-cpu (uop-rt/device->host-floats cpu-ctx buf-cpu (* m n))
                  floats-rocm (uop-rt/device->host-floats rocm-ctx buf-rocm (* m n))
                  diffs (map (fn [a b] (Math/abs (- (double a) (double b))))
                             (seq floats-cpu)
                             (seq floats-rocm))
                  max-err (reduce max 0.0 diffs)]
              (println "test-int4-unpack-rocm-wmma max-err:" max-err)
              (is (< max-err 0.08)))
            (finally
              (uop-rt/destroy-uop-executable! cpu-ctx exec-cpu)
              (uop-rt/destroy-uop-executable! rocm-ctx exec-rocm)))))))

  (testing "Subtest C — Short-Batch Prefill Wave32 WMMA GEMM (M = 14, N = 256, K = 256, group-size = 128)"
    (let [m 14 n 256 k 256
          invars [[:X [:tensor [14 256] :bf16]]
                  [:W_packed [:tensor [256 128] :i8]]
                  [:W_scale [:tensor [256 2] :bf16]]]
          ast [:steps
               [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
               [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
          uop-graph (uop-lower/ast->uop-graph "wmma_gemm_int4_short_batch" invars ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          hip-prog (render/render-kernel opt-k0 {:target :rocm})
          src (:source hip-prog)]
      (is (== 1 (count (:kernels sched))))
      (is (true? (:gemm-2d? opt-k0)))
      (is (str/includes? src "__shared__ short s_W[4][16][18];"))
      (is (str/includes? src "rdna3_wmma_bf16_16x16x16"))

      (when (uop-rt/rocm-available?)
        (let [cpu-ctx (uop-rt/init-uop-context! :uop-cpu)
              rocm-ctx (uop-rt/init-uop-context! :uop-rocm)
              x-data (short-array (repeatedly (* m k) #(f32->bf16 (- (rand 2.0) 1.0))))
              w-packed (byte-array (repeatedly (* n 128) #(byte (- (rand-int 256) 128))))
              w-scale (short-array (repeatedly (* n 2) #(f32->bf16 (+ 0.01 (rand 0.19)))))
              exec-cpu (uop-rt/compile-uop-executable cpu-ctx "wmma_gemm_int4_short_batch" invars ast [:Y])
              exec-rocm (uop-rt/compile-uop-executable rocm-ctx "wmma_gemm_int4_short_batch" invars ast [:Y])]
          (try
            (let [res-cpu (uop-rt/execute-uop-executable cpu-ctx exec-cpu [x-data w-packed w-scale])
                  res-rocm (uop-rt/execute-uop-executable rocm-ctx exec-rocm [x-data w-packed w-scale])
                  buf-cpu (get res-cpu :Y)
                  buf-rocm (get res-rocm :Y)
                  floats-cpu (uop-rt/device->host-floats cpu-ctx buf-cpu (* m n))
                  floats-rocm (uop-rt/device->host-floats rocm-ctx buf-rocm (* m n))
                  diffs (map (fn [a b] (Math/abs (- (double a) (double b))))
                             (seq floats-cpu)
                             (seq floats-rocm))
                  max-err (reduce max 0.0 diffs)]
              (println "test-int4-unpack-rocm-wmma-short-batch max-err:" max-err)
              (is (< max-err 0.08)))
            (finally
              (uop-rt/destroy-uop-executable! cpu-ctx exec-cpu)
              (uop-rt/destroy-uop-executable! rocm-ctx exec-rocm))))))))
