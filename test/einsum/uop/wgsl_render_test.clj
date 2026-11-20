(ns einsum.uop.wgsl-render-test
  "Generative property and unit tests for Tinygrad-style WebGPU WGSLRenderer (`render-wgsl` / `:uop-webgpu`)
   and F-D26-10 IEEE 754 tensor byte-stream canonicalization."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [einsum.graph.cas :as cas]
            [einsum.uop.core :as uop]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.rangeify :as rangeify]
            [einsum.uop.render :as render]
            [einsum.uop.runtime :as uop-rt]
            [einsum.uop.schedule :as schedule]))

;; -----------------------------------------------------------------------------
;; 1. Generative Property: Elementwise ALU Kernels Render Valid Core WGSL
;; -----------------------------------------------------------------------------

(defspec prop-wgsl-render-elementwise-alu
  40
  (prop/for-all [n (gen/choose 4 128)
                 alu-op (gen/elements [:uop/add :uop/sub :uop/mul :uop/max :uop/min])]
                (let [p0 (uop/uop-param 0 :f32 [n])
                      p1 (uop/uop-param 1 :f32 [n])
                      expr (uop/uop-alu alu-op p0 p1)
                      wgsl-prog (render/render-wgsl expr {:out-slot 2 :name "elem_alu"})
                      src (:source wgsl-prog)]
                  (and (= :webgpu (:target wgsl-prog))
                       (= "main" (:entry-point wgsl-prog))
                       (= [2 0 1] (:buffer-slots wgsl-prog))
                       (str/includes? src "@group(0) @binding(0) var<storage, read_write> data_0: array<f32>;")
                       (str/includes? src "@group(0) @binding(1) var<storage, read_write> data_1: array<f32>;")
                       (str/includes? src "@group(0) @binding(2) var<storage, read_write> data_2: array<f32>;")
                       (str/includes? src "@compute @workgroup_size(")
                       (str/includes? src "fn main(@builtin(workgroup_id) gidx_vec: vec3<u32>, @builtin(local_invocation_id) lidx_vec: vec3<u32>)")
                       (not (str/includes? src "enable subgroups;"))))))

;; -----------------------------------------------------------------------------
;; 2. Generative Property: Cooperative Workgroup Reductions & Barriers
;; -----------------------------------------------------------------------------

(defspec prop-wgsl-render-workgroup-reduction-and-barriers
  30
  (prop/for-all [rows (gen/choose 1 8)
                 k-mult (gen/choose 1 4)]
                (let [k (* 64 k-mult)
                      p0 (uop/uop-param 0 :f32 [rows k])
                      red (uop/uop-reshape (uop/uop-reduce p0 :add [1] false) [rows])
                      rk (rangeify/rangeify-kernel red {:out-slot 1})
                      opt-k (opt/optimize-kernel {:name "wgsl_red" :rangeified rk} {:target :rocm})
                      wgsl-prog (render/render-kernel opt-k {:target :uop-webgpu})
                      src (:source wgsl-prog)]
                  (and (= :webgpu (:target wgsl-prog))
                       (true? (:has-group? opt-k))
                       (str/includes? src "var<workgroup> temp_0: array<f32,")
                       (str/includes? src "workgroupBarrier();")
                       (str/includes? src "for (var s: u32 =")
                       (str/includes? src "if (lidx0 == 0 && valid_gidx)")
                       (not (str/includes? src "subgroupAdd"))))))

;; -----------------------------------------------------------------------------
;; 3. Unit & Generative Tests: quant4 (:int4-unpack) Packed u32 Dequant + GEMV
;; -----------------------------------------------------------------------------

(deftest test-wgsl-render-quant4-dequant-and-gemv
  (testing "render-wgsl emits u32 storage bindings, bit-shift/mask dequantization, workgroup local memory, and barriers for quant4 GEMV"
    (let [m 1 n 128 k 128
          invars [[:X [:tensor [m k] :bf16]]
                  [:W_packed [:tensor [n 64] :i8]]
                  [:W_scale [:tensor [n 1] :bf16]]]
          ast [:steps
               [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
               [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
          uop-graph (uop-lower/ast->uop-graph "wgsl_quant4_gemv" invars ast [:Y])
          sched (schedule/schedule-graph uop-graph)
          k0 (first (:kernels sched))
          opt-k0 (opt/optimize-kernel k0 {:target :rocm})
          wgsl-prog (render/render-wgsl opt-k0)
          src (:source wgsl-prog)]
      (is (= 1 (count (:kernels sched))))
      (is (= :webgpu (:target wgsl-prog)))
      ;; Output Y (:f32) is array<f32>, while X (:bf16), W_packed (:i8), W_scale (:bf16) bind as array<u32>
      (is (str/includes? src "@group(0) @binding(0) var<storage, read_write> data_0: array<f32>;"))
      (is (str/includes? src "var<storage, read_write> data_1: array<u32>;"))
      (is (str/includes? src "var<storage, read_write> data_2: array<u32>;"))
      (is (str/includes? src "var<storage, read_write> data_3: array<u32>;"))
      ;; Workgroup shared memory & barrier
      (is (str/includes? src "var<workgroup> temp_0: array<f32,"))
      (is (str/includes? src "workgroupBarrier();"))
      ;; u32 packed byte extraction + nibble bit-shift & 0xFu mask + bf16_to_f32 scale conversion
      (is (str/includes? src ">> 2u"))
      (is (str/includes? src "& 0xFFu"))
      (is (str/includes? src "& 0xFu"))
      (is (str/includes? src "bf16_to_f32("))
      ;; Compute entry point builtins
      (is (str/includes? src "@compute @workgroup_size("))
      (is (str/includes? src "@builtin(workgroup_id)"))
      (is (str/includes? src "@builtin(local_invocation_id)"))))

  (testing "init-uop-context! supports :uop-webgpu target"
    (let [ctx (uop-rt/init-uop-context! :uop-webgpu)]
      (is (= :webgpu (:uop-target ctx)))
      (is (= "uop-webgpu:wgsl" (:platform ctx))))))

(defspec prop-wgsl-quant4-gemv-kernel-structure
  20
  (prop/for-all [n (gen/elements [64 128 256])]
                (let [m 1 k 128
                      invars [[:X [:tensor [m k] :bf16]]
                              [:W_packed [:tensor [n 64] :i8]]
                              [:W_scale [:tensor [n 1] :bf16]]]
                      ast [:steps
                           [:int4-unpack [:W_u :n :k] [:W_packed :n :kh] [:W_scale :n :kg] {:group-size 128}]
                           [:= [:Y :m :n] [:float32 [:* [:X :m :k] [:W_u :n :k]]]]]
                      uop-graph (uop-lower/ast->uop-graph "prop_wgsl_quant4" invars ast [:Y])
                      sched (schedule/schedule-graph uop-graph)
                      k0 (first (:kernels sched))
                      wgsl-prog (render/render-wgsl k0)
                      src (:source wgsl-prog)]
                  (and (= :webgpu (:target wgsl-prog))
                       (str/includes? src "& 0xFu")
                       (str/includes? src "workgroupBarrier();")
                       (<= (reduce * 1 (:local-size wgsl-prog)) 256)))))

;; -----------------------------------------------------------------------------
;; 4. F-D26-10: IEEE 754 -0.0 -> +0.0 & NaN Canonicalization + Header Tests
;; -----------------------------------------------------------------------------

(defspec prop-f-d26-10-tensor-serialization-canonicality
  40
  (prop/for-all [vals (gen/not-empty (gen/vector (gen/double* {:infinite? false :NaN? false :min -500.0 :max 500.0}) 1 16))]
                (let [n (count vals)
                      f-pos (float-array (conj (mapv float vals) (float 0.0) Float/NaN))
                      f-neg (float-array (conj (mapv float vals)
                                               (Float/intBitsToFloat (unchecked-int 0x80000000))
                                               (Float/intBitsToFloat 0x7fc00123)))
                      bs-pos (cas/primitive-array->le-bytes f-pos)
                      bs-neg (cas/primitive-array->le-bytes f-neg)
                      expected-hdr (str "bitecho-tensor-v1|f32|[" (+ n 2) "]\n")
                      hdr-str (String. bs-pos 0 (count expected-hdr) "UTF-8")]
                  (and (= expected-hdr hdr-str)
                       (= (seq bs-pos) (seq bs-neg))
                       (= (cas/primitive-array-cid f-pos) (cas/primitive-array-cid f-neg))))))

;; -----------------------------------------------------------------------------
;; 5. Generative Property: WebGPU 2D Grid Folding (maxComputeWorkgroupsPerDimension = 65535)
;; -----------------------------------------------------------------------------

(defspec prop-wgsl-render-grid-2d-folding
  20
  (prop/for-all [blocks (gen/choose 65536 200000)]
                (let [n (* blocks 256)
                      p0 (uop/uop-param 0 :f32 [n])
                      p1 (uop/uop-param 1 :f32 [n])
                      expr (uop/uop-alu :uop/add p0 p1)
                      wgsl-prog (render/render-wgsl expr {:out-slot 2 :name "large_grid"})
                      [gx gy gz] (:global-size wgsl-prog)
                      src (:source wgsl-prog)]
                  (and (<= gx 65535)
                       (<= gy 65535)
                       (= 1 gz)
                       (> gy 1)
                       (>= (* gx gy) blocks)
                       (str/includes? src "let gidx1: i32 = i32(gidx_vec.y);")
                       (str/includes? src "let wg_id: i32 = (gidx0 + gidx1 * 65535);")))))

;; -----------------------------------------------------------------------------
;; 6. Generative Property: Packed BF16 Output Stores Use atomic<u32> CAS & Valid SSA Types
;; -----------------------------------------------------------------------------

(defspec prop-wgsl-render-bf16-packed-atomic-store
  20
  (prop/for-all [n (gen/choose 4 128)]
                (let [p0 (uop/uop-param 0 :f32 [n])
                      cast-bf16 (uop/uop-cast p0 :bf16)
                      wgsl-prog (render/render-wgsl cast-bf16 {:out-slot 1 :name "bf16_store"})
                      src (:source wgsl-prog)]
                  (and (= :webgpu (:target wgsl-prog))
                       (str/includes? src "@group(0) @binding(0) var<storage, read_write> data_0: array<atomic<u32>>;")
                       (str/includes? src "bf16_to_f32(f32_to_bf16(")
                       (str/includes? src "atomicCompareExchangeWeak(&data_0[")
                       (not (re-find #"let v_\d+: f32 = f32_to_bf16\(" src))))))
