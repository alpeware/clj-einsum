(ns einsum.uop.nv-render-test
  "Strict-TDD generative & contract tests for EINSUM-BIP-001 (`:uop-nv` direct Driver-API
   `libcuda.so.1` + `libnvrtc.so.13` -> PTX backend and Colab G4 Blackwell harness)."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.uop.core :as uop]
            [einsum.uop.opt :as opt]
            [einsum.uop.rangeify :as rangeify]
            [einsum.uop.render :as render]
            [einsum.uop.runtime :as uop-rt]))

;; -----------------------------------------------------------------------------
;; 1. Generative Property: Elementwise ALU Kernels Render Valid Zero-Header CUDA C
;; -----------------------------------------------------------------------------

(defspec prop-nv-render-elementwise-alu
  40
  (prop/for-all [n (gen/choose 4 128)
                 alu-op (gen/elements [:uop/add :uop/sub :uop/mul :uop/max :uop/min])]
                (let [p0 (uop/uop-param 0 :f32 [n])
                      p1 (uop/uop-param 1 :f32 [n])
                      expr (uop/uop-alu alu-op p0 p1)
                      rk (rangeify/rangeify-kernel expr {:out-slot 2})
                      opt-k (opt/optimize-kernel {:name "nv_elem_alu" :rangeified rk} {:target :nv})
                      prog1 (render/render-kernel opt-k {:target :nv})
                      prog2 (render/render-kernel opt-k {:target :uop-nv})
                      src (:source prog1)]
                  (and (= :nv (:target prog1))
                       (= (:kernel-hash prog1) (:kernel-hash prog2))
                       (= (:source prog1) (:source prog2))
                       (= [2 0 1] (:buffer-slots prog1))
                       (str/includes? src "extern \"C\" __global__ void nv_elem_alu(")
                       (str/includes? src "bf16_to_f32")
                       (str/includes? src "f32_to_bf16")
                       (not (str/includes? src "#include"))
                       (not (str/includes? src "ext_vector_type"))
                       (not (str/includes? src "__builtin_amdgcn"))))))

;; -----------------------------------------------------------------------------
;; 2. Generative Property: Cooperative Shared-Memory Reductions & __syncthreads()
;; -----------------------------------------------------------------------------

(defspec prop-nv-render-group-reduction-and-syncthreads
  30
  (prop/for-all [rows (gen/choose 1 8)
                 k-mult (gen/choose 1 4)]
                (let [k (* 64 k-mult)
                      p0 (uop/uop-param 0 :f32 [rows k])
                      red (uop/uop-reshape (uop/uop-reduce p0 :add [1] false) [rows])
                      rk (rangeify/rangeify-kernel red {:out-slot 1})
                      opt-k (opt/optimize-kernel {:name "nv_red" :rangeified rk} {:target :nv})
                      prog (render/render-kernel opt-k {:target :nv})
                      src (:source prog)]
                  (and (= :nv (:target prog))
                       (true? (:has-group? opt-k))
                       (str/includes? src "__shared__ float lds[")
                       (str/includes? src "__syncthreads();")
                       (not (str/includes? src "#include"))
                       (not (str/includes? src "__builtin_amdgcn"))))))

;; -----------------------------------------------------------------------------
;; 3. Unit Test: 2D BF16 GEMM Never Emits RDNA3 WMMA Intrinsics on :nv
;; -----------------------------------------------------------------------------

(deftest nv-render-bf16-gemm-no-wmma-test
  (testing "2D bf16 GEMM on :target :nv uses pure-bitwise bf16 helpers and zero RDNA3 WMMA intrinsics"
    (let [x (uop/uop-param 0 :f32 [16 32])
          w (uop/uop-param 1 :bf16 [32 32])
          w-f32 (uop/uop-cast w :f32)
          x-exp (uop/uop-expand (uop/uop-reshape x [16 1 32]) [16 32 32])
          w-exp (uop/uop-expand (uop/uop-reshape w-f32 [1 32 32]) [16 32 32])
          prod (uop/uop-alu :uop/mul x-exp w-exp)
          red (uop/uop-reshape (uop/uop-reduce prod :add [2] false) [16 32])
          rk (rangeify/rangeify-kernel red {:out-slot 2})
          opt-k (opt/optimize-kernel {:name "nv_bf16_gemm" :rangeified rk} {:target :nv})
          prog (render/render-kernel opt-k {:target :nv})
          src (:source prog)]
      (is (= :nv (:target prog)))
      (is (str/includes? src "extern \"C\" __global__ void nv_bf16_gemm("))
      (is (str/includes? src "bf16_to_f32("))
      (is (not (str/includes? src "rdna3_wmma_bf16_16x16x16")))
      (is (not (str/includes? src "__builtin_amdgcn")))
      (is (not (str/includes? src "ext_vector_type")))
      (is (not (str/includes? src "#include"))))))

;; -----------------------------------------------------------------------------
;; 4. Contract Test: Zero libcudart + Fail-Closed check-cu! / check-nvrtc! + Arch Flag
;; -----------------------------------------------------------------------------

(deftest nv-zero-libcudart-and-driver-contract-test
  (testing "runtime.clj contains zero libcudart references and formats SM arch flags cleanly"
    (let [rt-src (slurp (io/file "src/einsum/uop/runtime.clj"))]
      (is (not (str/includes? rt-src "libcudart"))
          "EINSUM-BIP-001 forbids libcudart — must bind directly to libcuda.so.1 + libnvrtc"))
    (is (= "--gpu-architecture=compute_75" (uop-rt/nv-arch-flag 7 5)))
    (is (= "--gpu-architecture=compute_120" (uop-rt/nv-arch-flag 12 0)))
    (is (nil? (uop-rt/check-cu! 0 "cuInit")))
    (is (nil? (uop-rt/check-nvrtc! 0 "nvrtcCompileProgram")))
    (let [cu-ex (try
                  (uop-rt/check-cu! 209 "cuModuleLoadDataEx" "ptxas fatal: invalid sm")
                  nil
                  (catch clojure.lang.ExceptionInfo e (ex-data e)))
          rtc-ex (try
                   (uop-rt/check-nvrtc! 6 "nvrtcCompileProgram" "error: undeclared identifier")
                   nil
                   (catch clojure.lang.ExceptionInfo e (ex-data e)))]
      (is (= 209 (:rc cu-ex)))
      (is (= "cuModuleLoadDataEx" (:op cu-ex)))
      (is (= "ptxas fatal: invalid sm" (:jit-log cu-ex)))
      (is (= 6 (:rc rtc-ex)))
      (is (= "nvrtcCompileProgram" (:op rtc-ex)))
      (is (= "error: undeclared identifier" (:compiler-log rtc-ex))))))

;; -----------------------------------------------------------------------------
;; 5. Ops Contract: Cost-Safe Colab Harness Script
;; -----------------------------------------------------------------------------

(deftest nv-colab-harness-script-test
  (testing "tools/colab_run.sh exists, is executable, and enforces cost-safe teardown"
    (let [f (io/file "tools/colab_run.sh")]
      (is (.exists f))
      (is (.canExecute f))
      (let [s (slurp f)]
        (is (str/includes? s "set -euo pipefail"))
        (is (str/includes? s "colab"))
        (is (str/includes? s "Active assignments: 0"))))))
