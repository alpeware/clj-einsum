(ns einsum.uop.runtime
  "Native Project Panama FFM Runtime for the `:uop` backend (`:uop`, `:uop-cpu`, `:uop-rocm`).
   Modeled on tinygrad's `runtime/ops_cpu.py` and `runtime/ops_hip.py` (Weeks 2 & 8 of Compilers for ML).
   - `:uop-cpu`: Compiles deduplicated C99 kernels via `gcc -O3 -march=native -ffast-math -shared -fPIC`
     into `~/.cache/clj_einsum/uop/`, loads via Panama `SymbolLookup/libraryLookup`, and invokes via `Linker`.
   - `:uop-rocm` / `:uop`: Compiles deduplicated HIP C++ kernels in-process via `libhiprtc.so` into HSACO
     binaries (cached on disk in `~/.cache/clj_einsum/uop/`), manages VRAM via `libamdhip64.so`, and dispatches
     kernels back-to-back on the default HIP stream with zero intermediate host-device synchronization."
  (:require [clojure.java.io :as io]
            [clojure.java.shell :as sh]
            [clojure.string :as str]
            [einsum.hardware :as hw]
            [einsum.logic.interpret :as interpret]
            [einsum.uop.lower :as uop-lower]
            [einsum.uop.opt :as opt]
            [einsum.uop.render :as render]
            [einsum.uop.schedule :as schedule])
  (:import [java.io File]
           [java.lang.foreign Arena FunctionDescriptor Linker Linker$Option MemoryLayout MemorySegment SymbolLookup ValueLayout]
           [java.lang.invoke MethodHandle]
           [java.nio.file Files StandardCopyOption]
           [java.util.concurrent ConcurrentHashMap]
           [java.util.concurrent.locks ReentrantLock]))

;; -----------------------------------------------------------------------------
;; 1. Data Type Sizes & Host Memory Conversions
;; -----------------------------------------------------------------------------

(def ^:private ^Class FLOAT-ARRAY-CLASS (Class/forName "[F"))
(def ^:private ^Class INT-ARRAY-CLASS (Class/forName "[I"))
(def ^:private ^Class SHORT-ARRAY-CLASS (Class/forName "[S"))
(def ^:private ^Class BYTE-ARRAY-CLASS (Class/forName "[B"))
(def ^:private ^Class DOUBLE-ARRAY-CLASS (Class/forName "[D"))
(def ^:private ^Class LONG-ARRAY-CLASS (Class/forName "[J"))
(def ^:private ^"[Ljava.lang.Object;" EMPTY-OBJECT-ARRAY (object-array 0))

(defn dtype-byte-size
  "Returns byte width for a UOp compute dtype."
  ^long [dtype]
  (case dtype
    (:bool :i1 :i8 :u8 :byte) 1
    (:i16 :u16 :f16 :bf16 :short) 2
    (:i32 :u32 :f32 :int :float) 4
    (:i64 :u64 :f64 :long :double) 8
    4))

(defn normalize-compute-dtype
  "Normalizes tensor dtype keyword to UOp compute dtype (`:bf16` and `:f16` compute as `:f32`)."
  [dtype]
  (let [dt (or dtype :f32)]
    (if (contains? #{:bf16 :f16 :bfloat16 :float} dt)
      :f32
      (case dt
        :int :i32
        :byte :i8
        :bool :i32
        :i1 :i32
        dt))))

(defn- sha256-hex
  "Computes lower-case hex SHA-256 of string `s`."
  ^String [^String s]
  (let [md (java.security.MessageDigest/getInstance "SHA-256")
        bytes (.digest md (.getBytes s "UTF-8"))
        sb (StringBuilder. 64)]
    (doseq [b bytes]
      (.append sb (format "%02x" (bit-and (int b) 0xff))))
    (.toString sb)))

(defn- ensure-cache-dir!
  "Ensures `~/.cache/clj_einsum/uop/` exists and returns its `java.io.File`."
  ^File []
  (let [dir (io/file (System/getProperty "user.home") ".cache" "clj_einsum" "uop")]
    (.mkdirs dir)
    dir))

;; -----------------------------------------------------------------------------
;; 2. HIP & HIPRTC Project Panama FFM Bindings (`/usr/lib64/libamdhip64.so`)
;; -----------------------------------------------------------------------------

(defonce ^:private hip-runtime-state (atom nil))

(defn- make-downcall
  ^MethodHandle [^Linker linker ^SymbolLookup lookup ^String sym-name ^FunctionDescriptor desc]
  (let [opt (.find lookup sym-name)]
    (when-not (.isPresent opt)
      (throw (ex-info (str "Native symbol not found: " sym-name) {:symbol sym-name})))
    (.downcallHandle linker ^MemorySegment (.get opt) desc (make-array Linker$Option 0))))

(defn init-hip-bindings!
  "Loads `libamdhip64.so` and `libhiprtc.so` via Project Panama FFM and initializes HIP device 0.
   Returns the HIP bindings map or nil if ROCm libraries / GPU hardware are unavailable."
  []
  (if-let [cached @hip-runtime-state]
    (when (:available? cached) cached)
    (let [state
          (try
            (let [hip-path (or (System/getenv "HIP_LIBRARY_PATH") "/usr/lib64/libamdhip64.so")
                  rtc-path (or (System/getenv "HIPRTC_LIBRARY_PATH") "/usr/lib64/libhiprtc.so")
                  hip-file (io/file hip-path)
                  rtc-file (io/file rtc-path)]
              (if-not (and (.exists hip-file) (.exists rtc-file))
                {:available? false :reason "ROCm HIP/HIPRTC shared libraries not found"}
                (let [_ (hw/ensure-amdgpu-active!)
                      lib-arena (Arena/ofShared)
                      linker (Linker/nativeLinker)
                      hip-lookup (SymbolLookup/libraryLookup (.getAbsolutePath hip-file) lib-arena)
                      rtc-lookup (SymbolLookup/libraryLookup (.getAbsolutePath rtc-file) lib-arena)
                      addr ValueLayout/ADDRESS
                      jint ValueLayout/JAVA_INT
                      jlong ValueLayout/JAVA_LONG

                      ;; hipInit(unsigned int flags) -> hipError_t
                      hipInit (make-downcall linker hip-lookup "hipInit"
                                             (FunctionDescriptor/of jint (into-array MemoryLayout [jint])))
                      ;; hipGetDeviceCount(int* count) -> hipError_t
                      hipGetDeviceCount (make-downcall linker hip-lookup "hipGetDeviceCount"
                                                       (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; hipMalloc(void** ptr, size_t size) -> hipError_t
                      hipMalloc (make-downcall linker hip-lookup "hipMalloc"
                                               (FunctionDescriptor/of jint (into-array MemoryLayout [addr jlong])))
                      ;; hipFree(void* ptr) -> hipError_t
                      hipFree (make-downcall linker hip-lookup "hipFree"
                                             (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind) -> hipError_t
                      hipMemcpy (make-downcall linker hip-lookup "hipMemcpy"
                                               (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jlong jint])))
                      ;; hipModuleLoadData(hipModule_t* module, const void* image) -> hipError_t
                      hipModuleLoadData (make-downcall linker hip-lookup "hipModuleLoadData"
                                                       (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      ;; hipModuleUnload(hipModule_t module) -> hipError_t
                      hipModuleUnload (make-downcall linker hip-lookup "hipModuleUnload"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname) -> hipError_t
                      hipModuleGetFunction (make-downcall linker hip-lookup "hipModuleGetFunction"
                                                          (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr addr])))
                      ;; hipModuleLaunchKernel(hipFunction_t f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint sharedMem, hipStream_t stream, void** params, void** extra)
                      hipModuleLaunchKernel (make-downcall linker hip-lookup "hipModuleLaunchKernel"
                                                           (FunctionDescriptor/of jint (into-array MemoryLayout
                                                                                                   [addr jint jint jint jint jint jint jint addr addr addr])))
                      ;; hipDeviceSynchronize() -> hipError_t
                      hipDeviceSynchronize (make-downcall linker hip-lookup "hipDeviceSynchronize"
                                                          (FunctionDescriptor/of jint (into-array MemoryLayout [])))
                      ;; hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags) -> hipError_t
                      hipHostRegister (make-downcall linker hip-lookup "hipHostRegister"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr jlong jint])))
                      ;; hipHostUnregister(void* hostPtr) -> hipError_t
                      hipHostUnregister (make-downcall linker hip-lookup "hipHostUnregister"
                                                       (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; hipHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags) -> hipError_t
                      hipHostGetDevicePointer (make-downcall linker hip-lookup "hipHostGetDevicePointer"
                                                             (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint])))

                      ;; HIPRTC bindings
                      ;; hiprtcCreateProgram(hiprtcProgram* prog, const char* src, const char* name, int numHeaders, const char* const* headers, const char* const* includeNames)
                      hiprtcCreateProgram (make-downcall linker rtc-lookup "hiprtcCreateProgram"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr addr jint addr addr])))
                      ;; hiprtcCompileProgram(hiprtcProgram prog, int numOptions, const char* const* options)
                      hiprtcCompileProgram (make-downcall linker rtc-lookup "hiprtcCompileProgram"
                                                          (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint addr])))
                      ;; hiprtcGetProgramLogSize(hiprtcProgram prog, size_t* logSizeRet)
                      hiprtcGetProgramLogSize (make-downcall linker rtc-lookup "hiprtcGetProgramLogSize"
                                                             (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      ;; hiprtcGetProgramLog(hiprtcProgram prog, char* log)
                      hiprtcGetProgramLog (make-downcall linker rtc-lookup "hiprtcGetProgramLog"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      ;; hiprtcGetCodeSize(hiprtcProgram prog, size_t* codeSizeRet)
                      hiprtcGetCodeSize (make-downcall linker rtc-lookup "hiprtcGetCodeSize"
                                                       (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      ;; hiprtcGetCode(hiprtcProgram prog, char* code)
                      hiprtcGetCode (make-downcall linker rtc-lookup "hiprtcGetCode"
                                                   (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      ;; hiprtcDestroyProgram(hiprtcProgram* prog)
                      hiprtcDestroyProgram (make-downcall linker rtc-lookup "hiprtcDestroyProgram"
                                                          (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))]
                  (with-open [tmp (Arena/ofConfined)]
                    (let [init-rc (int (.invokeWithArguments hipInit (into-array Object [(int 0)])))
                          cnt-seg (.allocate tmp ValueLayout/JAVA_INT)
                          cnt-rc (int (.invokeWithArguments hipGetDeviceCount (into-array Object [cnt-seg])))
                          dev-count (if (zero? cnt-rc) (.get cnt-seg ValueLayout/JAVA_INT 0) 0)]
                      (if (and (zero? init-rc) (zero? cnt-rc) (pos? dev-count))
                        {:available? true
                         :device-count dev-count
                         :arch (or (System/getenv "HSA_GPU_ARCH") "gfx1100")
                         :hipInit hipInit
                         :hipGetDeviceCount hipGetDeviceCount
                         :hipMalloc hipMalloc
                         :hipFree hipFree
                         :hipMemcpy hipMemcpy
                         :hipModuleLoadData hipModuleLoadData
                         :hipModuleUnload hipModuleUnload
                         :hipModuleGetFunction hipModuleGetFunction
                         :hipModuleLaunchKernel hipModuleLaunchKernel
                         :hipDeviceSynchronize hipDeviceSynchronize
                         :hipHostRegister hipHostRegister
                         :hipHostUnregister hipHostUnregister
                         :hipHostGetDevicePointer hipHostGetDevicePointer
                         :hiprtcCreateProgram hiprtcCreateProgram
                         :hiprtcCompileProgram hiprtcCompileProgram
                         :hiprtcGetProgramLogSize hiprtcGetProgramLogSize
                         :hiprtcGetProgramLog hiprtcGetProgramLog
                         :hiprtcGetCodeSize hiprtcGetCodeSize
                         :hiprtcGetCode hiprtcGetCode
                         :hiprtcDestroyProgram hiprtcDestroyProgram}
                        {:available? false
                         :reason (format "hipInit=%d, hipGetDeviceCount=%d, count=%d" init-rc cnt-rc dev-count)}))))))
            (catch Throwable t
              {:available? false :reason (.getMessage t)}))]
      (reset! hip-runtime-state state)
      (when (:available? state) state))))

(defn rocm-available?
  "Returns true if ROCm HIP runtime bindings are available on this system."
  []
  (boolean (:available? (init-hip-bindings!))))

(defn check-hip! [^long rc ^String op-name]
  (when-not (zero? rc)
    (throw (ex-info (format "HIP runtime error in %s: error code %d" op-name rc)
                    {:op op-name :hip-error rc}))))

;; -----------------------------------------------------------------------------
;; 2b. Intel OpenCL 3.0 NEO Project Panama FFM Bindings (`/usr/lib64/libOpenCL.so.1`)
;; -----------------------------------------------------------------------------

(defonce ^:private opencl-runtime-state (atom nil))

(def ^:private CL_DEVICE_TYPE_GPU (long 4))
(def ^:private CL_DEVICE_NAME (long 0x102B))
(def ^:private CL_DRIVER_VERSION (long 0x102D))
(def ^:private CL_MEM_READ_WRITE (long 1))
(def ^:private CL_MEM_USE_HOST_PTR (long 8))
(def ^:private CL_PROGRAM_BINARY_SIZES (long 0x1165))
(def ^:private CL_PROGRAM_BINARIES (long 0x1166))
(def ^:private CL_PROGRAM_BUILD_LOG (long 0x1183))

(defn check-cl! [^long rc ^String op-name]
  (when-not (zero? rc)
    (throw (ex-info (format "OpenCL runtime error in %s: error code %d" op-name rc)
                    {:op op-name :cl-error rc}))))

(defn init-opencl-bindings!
  "Loads `libOpenCL.so.1` via Project Panama FFM and initializes the Intel GPU OpenCL 3.0 NEO context and in-order command queue.
   Modeled on tinygrad's `tinygrad/runtime/ops_cl.py` (`CLDevice`, `CLCompiler`, `CLAllocator`).
   Returns the OpenCL bindings map or nil if OpenCL / Intel GPU hardware is unavailable."
  []
  (if-let [cached @opencl-runtime-state]
    (when (:available? cached) cached)
    (let [state
          (try
            (let [cl-path (or (System/getenv "OPENCL_LIBRARY_PATH") "/usr/lib64/libOpenCL.so.1")
                  cl-file (let [f (io/file cl-path)]
                            (if (.exists f) f (io/file "/usr/lib64/libOpenCL.so")))]
              (if-not (.exists cl-file)
                {:available? false :reason "OpenCL shared library (libOpenCL.so.1) not found"}
                (let [lib-arena (Arena/ofShared)
                      linker (Linker/nativeLinker)
                      cl-lookup (SymbolLookup/libraryLookup (.getAbsolutePath cl-file) lib-arena)
                      addr ValueLayout/ADDRESS
                      jint ValueLayout/JAVA_INT
                      jlong ValueLayout/JAVA_LONG

                      ;; clGetPlatformIDs(cl_uint num_entries, cl_platform_id* platforms, cl_uint* num_platforms) -> cl_int
                      clGetPlatformIDs (make-downcall linker cl-lookup "clGetPlatformIDs"
                                                      (FunctionDescriptor/of jint (into-array MemoryLayout [jint addr addr])))
                      ;; clGetDeviceIDs(cl_platform_id platform, cl_device_type device_type, cl_uint num_entries, cl_device_id* devices, cl_uint* num_devices) -> cl_int
                      clGetDeviceIDs (make-downcall linker cl-lookup "clGetDeviceIDs"
                                                    (FunctionDescriptor/of jint (into-array MemoryLayout [addr jlong jint addr addr])))
                      ;; clGetDeviceInfo(cl_device_id device, cl_device_info param_name, size_t param_value_size, void* param_value, size_t* param_value_size_ret) -> cl_int
                      clGetDeviceInfo (make-downcall linker cl-lookup "clGetDeviceInfo"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint jlong addr addr])))
                      ;; clCreateContext(const cl_context_properties* props, cl_uint num_devs, const cl_device_id* devs, void* pfn_notify, void* user_data, cl_int* errcode_ret) -> cl_context
                      clCreateContext (make-downcall linker cl-lookup "clCreateContext"
                                                     (FunctionDescriptor/of addr (into-array MemoryLayout [addr jint addr addr addr addr])))
                      ;; clCreateCommandQueueWithProperties(cl_context ctx, cl_device_id dev, const cl_queue_properties* props, cl_int* errcode_ret) -> cl_command_queue
                      clCreateCommandQueueWithProperties (make-downcall linker cl-lookup "clCreateCommandQueueWithProperties"
                                                                        (FunctionDescriptor/of addr (into-array MemoryLayout [addr addr addr addr])))
                      ;; clCreateBuffer(cl_context ctx, cl_mem_flags flags, size_t size, void* host_ptr, cl_int* errcode_ret) -> cl_mem
                      clCreateBuffer (make-downcall linker cl-lookup "clCreateBuffer"
                                                    (FunctionDescriptor/of addr (into-array MemoryLayout [addr jlong jlong addr addr])))
                      ;; clReleaseMemObject(cl_mem memobj) -> cl_int
                      clReleaseMemObject (make-downcall linker cl-lookup "clReleaseMemObject"
                                                        (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; clEnqueueWriteBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking, size_t offset, size_t size, const void* ptr, cl_uint n_wait, const cl_event* wait_list, cl_event* event) -> cl_int
                      clEnqueueWriteBuffer (make-downcall linker cl-lookup "clEnqueueWriteBuffer"
                                                          (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint jlong jlong addr jint addr addr])))
                      ;; clEnqueueReadBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking, size_t offset, size_t size, void* ptr, cl_uint n_wait, const cl_event* wait_list, cl_event* event) -> cl_int
                      clEnqueueReadBuffer (make-downcall linker cl-lookup "clEnqueueReadBuffer"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint jlong jlong addr jint addr addr])))
                      ;; clCreateProgramWithSource(cl_context ctx, cl_uint count, const char** strings, const size_t* lengths, cl_int* errcode_ret) -> cl_program
                      clCreateProgramWithSource (make-downcall linker cl-lookup "clCreateProgramWithSource"
                                                               (FunctionDescriptor/of addr (into-array MemoryLayout [addr jint addr addr addr])))
                      ;; clCreateProgramWithBinary(cl_context ctx, cl_uint num_devices, const cl_device_id* device_list, const size_t* lengths, const unsigned char** binaries, cl_int* binary_status, cl_int* errcode_ret) -> cl_program
                      clCreateProgramWithBinary (make-downcall linker cl-lookup "clCreateProgramWithBinary"
                                                               (FunctionDescriptor/of addr (into-array MemoryLayout [addr jint addr addr addr addr addr])))
                      ;; clBuildProgram(cl_program prog, cl_uint num_devices, const cl_device_id* device_list, const char* options, void* pfn_notify, void* user_data) -> cl_int
                      clBuildProgram (make-downcall linker cl-lookup "clBuildProgram"
                                                    (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint addr addr addr addr])))
                      ;; clGetProgramInfo(cl_program prog, cl_program_info param_name, size_t param_value_size, void* param_value, size_t* param_value_size_ret) -> cl_int
                      clGetProgramInfo (make-downcall linker cl-lookup "clGetProgramInfo"
                                                      (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint jlong addr addr])))
                      ;; clGetProgramBuildInfo(cl_program prog, cl_device_id dev, cl_program_build_info param_name, size_t param_value_size, void* param_value, size_t* param_value_size_ret) -> cl_int
                      clGetProgramBuildInfo (make-downcall linker cl-lookup "clGetProgramBuildInfo"
                                                           (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint jlong addr addr])))
                      ;; clReleaseProgram(cl_program prog) -> cl_int
                      clReleaseProgram (make-downcall linker cl-lookup "clReleaseProgram"
                                                      (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      ;; clCreateKernel(cl_program prog, const char* kernel_name, cl_int* errcode_ret) -> cl_kernel
                      clCreateKernel (make-downcall linker cl-lookup "clCreateKernel"
                                                    (FunctionDescriptor/of addr (into-array MemoryLayout [addr addr addr])))
                      ;; clSetKernelArg(cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void* arg_value) -> cl_int
                      clSetKernelArg (make-downcall linker cl-lookup "clSetKernelArg"
                                                    (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint jlong addr])))
                      ;; clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel kernel, cl_uint work_dim, const size_t* global_work_offset, const size_t* global_work_size, const size_t* local_work_size, cl_uint n_wait, const cl_event* wait_list, cl_event* event) -> cl_int
                      clEnqueueNDRangeKernel (make-downcall linker cl-lookup "clEnqueueNDRangeKernel"
                                                            (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint addr addr addr jint addr addr])))
                      ;; clFinish(cl_command_queue q) -> cl_int
                      clFinish (make-downcall linker cl-lookup "clFinish"
                                              (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))]
                  (with-open [tmp (Arena/ofConfined)]
                    (let [plat-slot (.allocate tmp ValueLayout/ADDRESS)
                          nplat-slot (.allocate tmp ValueLayout/JAVA_INT)
                          rc-plat (int (.invokeWithArguments clGetPlatformIDs (into-array Object [(int 1) plat-slot nplat-slot])))
                          nplat (if (zero? rc-plat) (.get nplat-slot ValueLayout/JAVA_INT 0) 0)]
                      (if-not (and (zero? rc-plat) (pos? nplat))
                        {:available? false :reason (format "clGetPlatformIDs=%d, count=%d" rc-plat nplat)}
                        (let [plat (.get plat-slot ValueLayout/ADDRESS 0)
                              dev-slot (.allocate lib-arena ValueLayout/ADDRESS)
                              ndev-slot (.allocate tmp ValueLayout/JAVA_INT)
                              rc-dev (int (.invokeWithArguments clGetDeviceIDs
                                                                (into-array Object [plat CL_DEVICE_TYPE_GPU (int 1) dev-slot ndev-slot])))
                              ndev (if (zero? rc-dev) (.get ndev-slot ValueLayout/JAVA_INT 0) 0)]
                          (if-not (and (zero? rc-dev) (pos? ndev))
                            {:available? false :reason (format "clGetDeviceIDs=%d, count=%d" rc-dev ndev)}
                            (let [dev (.get dev-slot ValueLayout/ADDRESS 0)
                                  err-slot (.allocate tmp ValueLayout/JAVA_INT)
                                  cl-ctx ^MemorySegment (.invokeWithArguments clCreateContext
                                                                              (into-array Object [MemorySegment/NULL (int 1) dev-slot
                                                                                                  MemorySegment/NULL MemorySegment/NULL err-slot]))
                                  rc-ctx (.get err-slot ValueLayout/JAVA_INT 0)
                                  cl-queue ^MemorySegment (when (zero? rc-ctx)
                                                            (.invokeWithArguments clCreateCommandQueueWithProperties
                                                                                  (into-array Object [cl-ctx dev MemorySegment/NULL err-slot])))
                                  rc-q (if (zero? rc-ctx) (.get err-slot ValueLayout/JAVA_INT 0) rc-ctx)
                                  dev-name (with-open [info-tmp (Arena/ofConfined)]
                                             (let [sz-slot (.allocate info-tmp ValueLayout/JAVA_LONG)
                                                   rc0 (int (.invokeWithArguments clGetDeviceInfo
                                                                                  (into-array Object [dev (int CL_DEVICE_NAME) (long 0) MemorySegment/NULL sz-slot])))]
                                               (if (zero? rc0)
                                                 (let [sz (max 1 (.get sz-slot ValueLayout/JAVA_LONG 0))
                                                       buf (.allocate info-tmp (inc sz))
                                                       _ (.invokeWithArguments clGetDeviceInfo
                                                                               (into-array Object [dev (int CL_DEVICE_NAME) (long sz) buf MemorySegment/NULL]))
                                                       ba (byte-array (int (dec sz)))]
                                                   (MemorySegment/copy buf ValueLayout/JAVA_BYTE 0 ba 0 (int (dec sz)))
                                                   (.trim (String. ba java.nio.charset.StandardCharsets/UTF_8)))
                                                 "Intel(R) Arc(TM) Graphics")))
                                  drv-ver (with-open [info-tmp (Arena/ofConfined)]
                                            (let [sz-slot (.allocate info-tmp ValueLayout/JAVA_LONG)
                                                  rc0 (int (.invokeWithArguments clGetDeviceInfo
                                                                                 (into-array Object [dev (int CL_DRIVER_VERSION) (long 0) MemorySegment/NULL sz-slot])))]
                                              (if (zero? rc0)
                                                (let [sz (max 1 (.get sz-slot ValueLayout/JAVA_LONG 0))
                                                      buf (.allocate info-tmp (inc sz))
                                                      _ (.invokeWithArguments clGetDeviceInfo
                                                                              (into-array Object [dev (int CL_DRIVER_VERSION) (long sz) buf MemorySegment/NULL]))
                                                      ba (byte-array (int (dec sz)))]
                                                  (MemorySegment/copy buf ValueLayout/JAVA_BYTE 0 ba 0 (int (dec sz)))
                                                  (.trim (String. ba java.nio.charset.StandardCharsets/UTF_8)))
                                                "NEO")))]
                              (if (and (zero? rc-ctx) (zero? rc-q))
                                {:available? true
                                 :device-count ndev
                                 :device-name dev-name
                                 :driver-version drv-ver
                                 :arch "xe2-lpg"
                                 :platform-handle plat
                                 :device-handle dev
                                 :device-slot dev-slot
                                 :context-handle cl-ctx
                                 :queue-handle cl-queue
                                 :clCreateBuffer clCreateBuffer
                                 :clReleaseMemObject clReleaseMemObject
                                 :clEnqueueWriteBuffer clEnqueueWriteBuffer
                                 :clEnqueueReadBuffer clEnqueueReadBuffer
                                 :clCreateProgramWithSource clCreateProgramWithSource
                                 :clCreateProgramWithBinary clCreateProgramWithBinary
                                 :clBuildProgram clBuildProgram
                                 :clGetProgramInfo clGetProgramInfo
                                 :clGetProgramBuildInfo clGetProgramBuildInfo
                                 :clReleaseProgram clReleaseProgram
                                 :clCreateKernel clCreateKernel
                                 :clSetKernelArg clSetKernelArg
                                 :clEnqueueNDRangeKernel clEnqueueNDRangeKernel
                                 :clFinish clFinish}
                                {:available? false
                                 :reason (format "clCreateContext=%d, clCreateCommandQueue=%d" rc-ctx rc-q)}))))))))))
            (catch Throwable t
              {:available? false :reason (.getMessage t)}))]
      (reset! opencl-runtime-state state)
      (when (:available? state) state))))

(defn intel-available?
  "Returns true if Intel OpenCL GPU runtime bindings are available on this system."
  []
  (boolean (:available? (init-opencl-bindings!))))

;; -----------------------------------------------------------------------------
;; 2c. Direct NVIDIA Driver API (`libcuda.so.1`) & NVRTC (`libnvrtc.so.13`) FFM
;;     (EINSUM-BIP-001: Zero CUDA runtime dependency; PTX via cuModuleLoadDataEx)
;; -----------------------------------------------------------------------------

(defonce ^:private nv-runtime-state (atom nil))

(def ^:private CU_JIT_ERROR_LOG_BUFFER (int 5))
(def ^:private CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES (int 6))

(defn nv-arch-flag
  "Formats NVRTC virtual architecture flag from device compute capability `(major, minor)`."
  ^String [^long major ^long minor]
  (str "--gpu-architecture=compute_" major minor))

(defn check-cu!
  "Fails closed with structured `ex-info` when a CUDA Driver API call returns non-zero `rc`."
  ([^long rc ^String op-name]
   (check-cu! rc op-name nil))
  ([^long rc ^String op-name jit-log]
   (when-not (zero? rc)
     (throw (ex-info (str "CUDA Driver API error in " op-name ": rc=" rc
                          (when (and jit-log (not (str/blank? jit-log)))
                            (str "\nPTXAS JIT log:\n" jit-log)))
                     (cond-> {:op op-name :rc rc :backend :nv}
                       (some? jit-log) (assoc :jit-log jit-log)))))))

(defn check-nvrtc!
  "Fails closed with structured `ex-info` when an NVRTC call returns non-zero `rc`."
  ([^long rc ^String op-name]
   (check-nvrtc! rc op-name nil))
  ([^long rc ^String op-name compiler-log]
   (when-not (zero? rc)
     (throw (ex-info (str "NVRTC error in " op-name ": rc=" rc
                          (when (and compiler-log (not (str/blank? compiler-log)))
                            (str "\nNVRTC log:\n" compiler-log)))
                     (cond-> {:op op-name :rc rc :backend :nv}
                       (some? compiler-log) (assoc :compiler-log compiler-log)))))))

(defn- find-first-existing-lib
  ^String [env-var candidates]
  (or (when-let [p (System/getenv env-var)]
        (when (.exists (io/file p)) p))
      (some (fn [^String p] (when (.exists (io/file p)) p)) candidates)))

(defn init-nv-bindings!
  "Loads `libcuda.so.1` (Driver API) and `libnvrtc.so.13`/`libnvrtc.so` via Java 25 Project
   Panama FFM, initializes device 0 with ABI-stable `cuDevicePrimaryCtxRetain`, and queries SM
   compute capability (`compute_75`, `compute_120`, etc.). Returns bindings map or nil if unavailable."
  []
  (if-let [cached @nv-runtime-state]
    (when (:available? cached) cached)
    (let [state
          (try
            (let [cu-path (find-first-existing-lib
                           "CUDA_DRIVER_LIBRARY_PATH"
                           ["/usr/lib64-nvidia/libcuda.so.1"
                            "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
                            "/usr/lib64/libcuda.so.1"])
                  rtc-path (find-first-existing-lib
                            "NVRTC_LIBRARY_PATH"
                            ["/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13"
                             "/usr/local/cuda/lib64/libnvrtc.so.13"
                             "/usr/local/cuda/lib64/libnvrtc.so.12"
                             "/usr/local/cuda/lib64/libnvrtc.so"
                             "/usr/lib/x86_64-linux-gnu/libnvrtc.so"])]
              (if-not (and cu-path rtc-path)
                {:available? false :reason "NVIDIA Driver (libcuda.so.1) or NVRTC library not found"}
                (let [lib-arena (Arena/ofShared)
                      linker (Linker/nativeLinker)
                      cu-lookup (SymbolLookup/libraryLookup cu-path lib-arena)
                      rtc-lookup (SymbolLookup/libraryLookup rtc-path lib-arena)
                      addr ValueLayout/ADDRESS
                      jint ValueLayout/JAVA_INT
                      jlong ValueLayout/JAVA_LONG
                      cuInit (make-downcall linker cu-lookup "cuInit"
                                            (FunctionDescriptor/of jint (into-array MemoryLayout [jint])))
                      cuDeviceGetCount (make-downcall linker cu-lookup "cuDeviceGetCount"
                                                      (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      cuDeviceGet (make-downcall linker cu-lookup "cuDeviceGet"
                                                 (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint])))
                      cuDeviceGetName (make-downcall linker cu-lookup "cuDeviceGetName"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint jint])))
                      cuDeviceComputeCapability (make-downcall linker cu-lookup "cuDeviceComputeCapability"
                                                               (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint])))
                      cuDevicePrimaryCtxRetain (make-downcall linker cu-lookup "cuDevicePrimaryCtxRetain"
                                                              (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint])))
                      cuCtxSetCurrent (make-downcall linker cu-lookup "cuCtxSetCurrent"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      cuDevicePrimaryCtxRelease (make-downcall linker cu-lookup "cuDevicePrimaryCtxRelease"
                                                               (FunctionDescriptor/of jint (into-array MemoryLayout [jint])))
                      cuCtxSynchronize (make-downcall linker cu-lookup "cuCtxSynchronize"
                                                      (FunctionDescriptor/of jint (into-array MemoryLayout [])))
                      cuMemAlloc (make-downcall linker cu-lookup "cuMemAlloc_v2"
                                                (FunctionDescriptor/of jint (into-array MemoryLayout [addr jlong])))
                      cuMemFree (make-downcall linker cu-lookup "cuMemFree_v2"
                                               (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      cuMemcpyHtoD (make-downcall linker cu-lookup "cuMemcpyHtoD_v2"
                                                  (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jlong])))
                      cuMemcpyDtoH (make-downcall linker cu-lookup "cuMemcpyDtoH_v2"
                                                  (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jlong])))
                      cuModuleLoadDataEx (make-downcall linker cu-lookup "cuModuleLoadDataEx"
                                                        (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr jint addr addr])))
                      cuModuleUnload (make-downcall linker cu-lookup "cuModuleUnload"
                                                    (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))
                      cuModuleGetFunction (make-downcall linker cu-lookup "cuModuleGetFunction"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr addr])))
                      cuLaunchKernel (make-downcall linker cu-lookup "cuLaunchKernel"
                                                    (FunctionDescriptor/of jint
                                                                           (into-array MemoryLayout
                                                                                       [addr jint jint jint jint jint jint jint addr addr addr])))
                      nvrtcCreateProgram (make-downcall linker rtc-lookup "nvrtcCreateProgram"
                                                        (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr addr jint addr addr])))
                      nvrtcCompileProgram (make-downcall linker rtc-lookup "nvrtcCompileProgram"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr jint addr])))
                      nvrtcGetProgramLogSize (make-downcall linker rtc-lookup "nvrtcGetProgramLogSize"
                                                            (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      nvrtcGetProgramLog (make-downcall linker rtc-lookup "nvrtcGetProgramLog"
                                                        (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      nvrtcGetPTXSize (make-downcall linker rtc-lookup "nvrtcGetPTXSize"
                                                     (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      nvrtcGetPTX (make-downcall linker rtc-lookup "nvrtcGetPTX"
                                                 (FunctionDescriptor/of jint (into-array MemoryLayout [addr addr])))
                      nvrtcDestroyProgram (make-downcall linker rtc-lookup "nvrtcDestroyProgram"
                                                         (FunctionDescriptor/of jint (into-array MemoryLayout [addr])))]
                  (with-open [tmp (Arena/ofConfined)]
                    (let [rc-init (int (.invokeWithArguments cuInit (into-array Object [(int 0)])))
                          cnt-slot (.allocate tmp jint)
                          rc-cnt (when (zero? rc-init)
                                   (int (.invokeWithArguments cuDeviceGetCount (into-array Object [cnt-slot]))))
                          dev-count (if (and (zero? rc-init) (zero? rc-cnt))
                                      (.get cnt-slot jint 0)
                                      0)]
                      (if (pos? dev-count)
                        (let [dev-slot (.allocate tmp jint)
                              _ (check-cu! (int (.invokeWithArguments cuDeviceGet (into-array Object [dev-slot (int 0)]))) "cuDeviceGet")
                              dev-id (.get dev-slot jint 0)
                              maj-slot (.allocate tmp jint)
                              min-slot (.allocate tmp jint)
                              _ (check-cu! (int (.invokeWithArguments cuDeviceComputeCapability (into-array Object [maj-slot min-slot (int dev-id)])))
                                           "cuDeviceComputeCapability")
                              sm-major (long (.get maj-slot jint 0))
                              sm-minor (long (.get min-slot jint 0))
                              name-seg (.allocate tmp (long 256))
                              _ (check-cu! (int (.invokeWithArguments cuDeviceGetName (into-array Object [name-seg (int 256) (int dev-id)])))
                                           "cuDeviceGetName")
                              dev-name (.getString name-seg 0)
                              ctx-slot (.allocate tmp addr)
                              _ (check-cu! (int (.invokeWithArguments cuDevicePrimaryCtxRetain (into-array Object [ctx-slot (int dev-id)])))
                                           "cuDevicePrimaryCtxRetain")
                              cu-ctx (.get ctx-slot addr 0)
                              _ (check-cu! (int (.invokeWithArguments cuCtxSetCurrent (into-array Object [cu-ctx])))
                                           "cuCtxSetCurrent")]
                          {:available? true
                           :device-count dev-count
                           :device-id dev-id
                           :device-name dev-name
                           :sm-major sm-major
                           :sm-minor sm-minor
                           :arch (str "sm_" sm-major sm-minor)
                           :arch-flag (nv-arch-flag sm-major sm-minor)
                           :cu-ctx cu-ctx
                           :arena lib-arena
                           :cuInit cuInit
                           :cuDeviceGetCount cuDeviceGetCount
                           :cuDeviceGet cuDeviceGet
                           :cuDeviceGetName cuDeviceGetName
                           :cuDeviceComputeCapability cuDeviceComputeCapability
                           :cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain
                           :cuCtxSetCurrent cuCtxSetCurrent
                           :cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease
                           :cuCtxSynchronize cuCtxSynchronize
                           :cuMemAlloc cuMemAlloc
                           :cuMemFree cuMemFree
                           :cuMemcpyHtoD cuMemcpyHtoD
                           :cuMemcpyDtoH cuMemcpyDtoH
                           :cuModuleLoadDataEx cuModuleLoadDataEx
                           :cuModuleUnload cuModuleUnload
                           :cuModuleGetFunction cuModuleGetFunction
                           :cuLaunchKernel cuLaunchKernel
                           :nvrtcCreateProgram nvrtcCreateProgram
                           :nvrtcCompileProgram nvrtcCompileProgram
                           :nvrtcGetProgramLogSize nvrtcGetProgramLogSize
                           :nvrtcGetProgramLog nvrtcGetProgramLog
                           :nvrtcGetPTXSize nvrtcGetPTXSize
                           :nvrtcGetPTX nvrtcGetPTX
                           :nvrtcDestroyProgram nvrtcDestroyProgram})
                        {:available? false
                         :reason (str "cuInit/cuDeviceGetCount found 0 NVIDIA devices (rc=" rc-init ")")}))))))
            (catch Throwable t
              {:available? false :reason (.getMessage t)}))]
      (reset! nv-runtime-state state)
      (when (:available? state) state))))

(defn nv-available?
  "Returns true if NVIDIA Driver API (`libcuda.so.1`) + NVRTC and at least one GPU are available."
  []
  (boolean (:available? (init-nv-bindings!))))

(defn- ensure-nv-ctx!
  "Validates that the NVIDIA Driver API bindings are available and binds the primary context
   to the calling thread (EINSUM-BIP-001 / Axiom L3: fails closed instead of NPE)."
  [nv]
  (when-not (and (map? nv) (:available? nv) (:cuCtxSetCurrent nv) (:cu-ctx nv))
    (throw (ex-info "NVIDIA Driver API (:uop-nv) is not available"
                    {:nv (select-keys (or nv {}) [:available? :reason])})))
  (let [^MethodHandle set-ctx (:cuCtxSetCurrent nv)]
    (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)])))
               "cuCtxSetCurrent")
    nv))

;; -----------------------------------------------------------------------------
;; 3. Device Buffer Allocation, Host <-> Device Transfers, & Cleanup
;; -----------------------------------------------------------------------------

(defn uop-buffer?
  "Returns true if `x` is a UOp device buffer map."
  [x]
  (and (map? x) (true? (:uop-buffer? x))))

(defn allocate-device-buffer
  "Allocates an uninitialized device buffer of `elem-count` elements of `dtype` on `ctx`."
  [ctx shape dtype]
  (let [target (or (:uop-target ctx) :cpu)
        storage-dt (or dtype :f32)
        elem-count (long (reduce * 1 shape))
        byte-size (max 8 (* elem-count (dtype-byte-size storage-dt)))]
    (cond
      (= target :rocm)
      (let [hip (or (:hip ctx) (init-hip-bindings!))
            ^MethodHandle hipMalloc (:hipMalloc hip)]
        (with-open [tmp (Arena/ofConfined)]
          (let [ptr-slot (.allocate tmp ValueLayout/ADDRESS)
                rc (int (.invokeWithArguments hipMalloc (into-array Object [ptr-slot (long byte-size)])))]
            (if (zero? rc)
              (let [dptr (.get ptr-slot ValueLayout/ADDRESS 0)]
                {:uop-buffer? true
                 :target :rocm
                 :dtype storage-dt
                 :orig-dtype storage-dt
                 :shape (vec shape)
                 :size elem-count
                 :byte-size byte-size
                 :ptr dptr
                 :owned? true})
              ;; Fallback for large allocations (e.g. rc=2 hipErrorOutOfMemory): host-pinned mapped memory
              (let [buf-arena (Arena/ofShared)
                    seg (.allocate buf-arena (long byte-size) 64)
                    ^MethodHandle hip-host-reg (:hipHostRegister hip)
                    ^MethodHandle hip-host-get-dev (:hipHostGetDevicePointer hip)
                    rc-reg (int (.invokeWithArguments hip-host-reg (into-array Object [seg (long byte-size) (int 2)])))
                    _ (check-hip! rc-reg "hipHostRegister fallback")
                    rc-get (int (.invokeWithArguments hip-host-get-dev (into-array Object [ptr-slot seg (int 0)])))
                    _ (check-hip! rc-get "hipHostGetDevicePointer fallback")
                    dptr (.get ptr-slot ValueLayout/ADDRESS 0)]
                {:uop-buffer? true
                 :target :rocm
                 :dtype storage-dt
                 :orig-dtype storage-dt
                 :shape (vec shape)
                 :size elem-count
                 :byte-size byte-size
                 :ptr dptr
                 :arena buf-arena
                 :host-registered-seg seg
                 :owned? true})))))

      (= target :nv)
      (let [nv (or (:nv ctx) (init-nv-bindings!))
            ^MethodHandle set-ctx (:cuCtxSetCurrent nv)
            ^MethodHandle cuMemAlloc (:cuMemAlloc nv)]
        (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
        (with-open [tmp (Arena/ofConfined)]
          (let [ptr-slot (.allocate tmp ValueLayout/ADDRESS)
                rc (int (.invokeWithArguments cuMemAlloc (into-array Object [ptr-slot (long byte-size)])))]
            (check-cu! rc "cuMemAlloc_v2")
            (let [dptr (.get ptr-slot ValueLayout/ADDRESS 0)]
              {:uop-buffer? true
               :target :nv
               :dtype storage-dt
               :orig-dtype storage-dt
               :shape (vec shape)
               :size elem-count
               :byte-size byte-size
               :ptr dptr
               :owned? true}))))

      (= target :intel)
      (let [cl (or (:opencl ctx) (init-opencl-bindings!))
            ^MethodHandle clCreateBuffer (:clCreateBuffer cl)
            cl-ctx (:context-handle cl)]
        (with-open [tmp (Arena/ofConfined)]
          (let [err-slot (.allocate tmp ValueLayout/JAVA_INT)
                cl-mem ^MemorySegment (.invokeWithArguments clCreateBuffer
                                                            (into-array Object [cl-ctx CL_MEM_READ_WRITE (long byte-size)
                                                                                MemorySegment/NULL err-slot]))
                rc (.get err-slot ValueLayout/JAVA_INT 0)]
            (check-cl! rc "clCreateBuffer")
            {:uop-buffer? true
             :target :intel
             :dtype storage-dt
             :orig-dtype storage-dt
             :shape (vec shape)
             :size elem-count
             :byte-size byte-size
             :ptr cl-mem
             :owned? true})))

      :else
      (let [buf-arena (Arena/ofShared)
            seg (.allocate buf-arena (long byte-size) 64)]
        {:uop-buffer? true
         :target :cpu
         :dtype storage-dt
         :orig-dtype storage-dt
         :shape (vec shape)
         :size elem-count
         :byte-size byte-size
         :ptr seg
         :arena buf-arena
         :owned? true}))))

(defn destroy-buffer!
  "Frees a UOp device buffer (`hipFree` on `:rocm`, `clReleaseMemObject` on `:intel`, or closes shared `Arena` on `:cpu`)."
  [ctx buf]
  (when (and (uop-buffer? buf) (:owned? buf))
    (try
      (case (:target buf)
        :rocm
        (when-let [hip (or (:hip ctx) @hip-runtime-state)]
          (if-let [host-seg (:host-registered-seg buf)]
            (let [^MethodHandle hip-host-unreg (:hipHostUnregister hip)
                  rc (int (.invokeWithArguments hip-host-unreg (into-array Object [host-seg])))]
              (when-let [^Arena a (:arena buf)]
                (.close a))
              (check-hip! rc "hipHostUnregister"))
            (let [^MethodHandle hipFree (:hipFree hip)
                  ^MemorySegment dptr (:ptr buf)]
              (when (and dptr (not (.equals MemorySegment/NULL dptr)))
                (let [rc (int (.invokeWithArguments hipFree (into-array Object [dptr])))]
                  (check-hip! rc "hipFree"))))))

        :nv
        (when-let [nv (or (:nv ctx) @nv-runtime-state)]
          (when (:available? nv)
            (let [^MethodHandle set-ctx (:cuCtxSetCurrent nv)
                  ^MethodHandle cuMemFree (:cuMemFree nv)
                  ^MemorySegment dptr (:ptr buf)]
              (when (and dptr (not (.equals MemorySegment/NULL dptr)))
                (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
                (check-cu! (int (.invokeWithArguments cuMemFree (into-array Object [dptr]))) "cuMemFree_v2")))))

        :intel
        (when-let [cl (or (:opencl ctx) @opencl-runtime-state)]
          (let [^MethodHandle clReleaseMemObject (:clReleaseMemObject cl)
                ^MemorySegment cl-mem (:ptr buf)]
            (when (and cl-mem (not (.equals MemorySegment/NULL cl-mem)))
              (let [rc (int (.invokeWithArguments clReleaseMemObject (into-array Object [cl-mem])))]
                (check-cl! rc "clReleaseMemObject"))))
          (when-let [^Arena a (:arena buf)]
            (.close a)))

        (when-let [^Arena a (:arena buf)]
          (.close a)))
      (catch Throwable _ nil))))

(defn- f32->bf16-short
  "Converts float `f` to 16-bit BF16 representation as a primitive short."
  [f]
  (short (interpret/f32->bf16 f)))

(defn- populate-host-segment!
  "Writes `host-data` into off-heap `MemorySegment` `dst-seg` of `storage-dt` (`:f32`, `:bf16`, `:i32`, `:i8`, `:f64`).
   Transparently handles `:bf16` <-> `:f32` conversion or zero-copy short array/segment copies."
  [^MemorySegment dst-seg host-data elem-count orig-dtype storage-dt]
  (let [elem-count (long elem-count)]
    (cond
      ;; 1. Already a MemorySegment
      (instance? MemorySegment host-data)
      (let [^MemorySegment src-seg host-data
            src-bytes (.byteSize src-seg)
            dst-bytes (* elem-count (dtype-byte-size storage-dt))]
        (cond
          (and (= orig-dtype :bf16) (= storage-dt :f32) (== src-bytes (* 2 elem-count)))
          ;; Upcast bf16 MemorySegment to f32
          (let [^shorts tmp-shorts (short-array elem-count)
                ^floats tmp-floats (float-array elem-count)]
            (MemorySegment/copy src-seg ValueLayout/JAVA_SHORT_UNALIGNED (long 0) tmp-shorts 0 (int elem-count))
            (dotimes [i elem-count]
              (aset tmp-floats i (float (interpret/bf16->f32 (aget tmp-shorts i)))))
            (MemorySegment/copy tmp-floats 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int elem-count)))

          (and (= orig-dtype :f32) (= storage-dt :bf16) (== src-bytes (* 4 elem-count)))
          ;; Downcast f32 MemorySegment to bf16
          (let [^floats tmp-floats (float-array elem-count)
                ^shorts tmp-shorts (short-array elem-count)]
            (MemorySegment/copy src-seg ValueLayout/JAVA_FLOAT_UNALIGNED (long 0) tmp-floats 0 (int elem-count))
            (dotimes [i elem-count]
              (aset tmp-shorts i (f32->bf16-short (aget tmp-floats i))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int elem-count)))

          :else
          (MemorySegment/copy src-seg (long 0) dst-seg (long 0) (min src-bytes dst-bytes))))

      ;; 2. Float array
      (instance? FLOAT-ARRAY-CLASS host-data)
      (let [^floats arr host-data
            n (min elem-count (alength arr))]
        (if (= storage-dt :bf16)
          (let [^shorts tmp-shorts (short-array n)]
            (dotimes [i n]
              (let [v (aget arr i)]
                ;; Zero-initialized staging array canonicalizes -0.0f (0x8000) to +0.0f (0x0000)
                ;; and avoids per-element conversion overhead on zero-filled KV caches and tensors.
                (when-not (zero? v)
                  (aset tmp-shorts i (f32->bf16-short v)))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n)))
          (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int n))))

      ;; 3. Int array
      (instance? INT-ARRAY-CLASS host-data)
      (let [^ints arr host-data
            n (min elem-count (alength arr))]
        (cond
          (= storage-dt :f32)
          (let [^floats tmp-floats (float-array n)]
            (dotimes [i n]
              (aset tmp-floats i (float (aget arr i))))
            (MemorySegment/copy tmp-floats 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int n)))

          (= storage-dt :bf16)
          (let [^shorts tmp-shorts (short-array n)]
            (dotimes [i n]
              (let [v (aget arr i)]
                ;; Zero-initialized staging array canonicalizes -0.0f (0x8000) to +0.0f (0x0000)
                ;; and avoids per-element conversion overhead on zero-filled KV caches and tensors.
                (when-not (zero? v)
                  (aset tmp-shorts i (f32->bf16-short (float v))))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n)))

          (= storage-dt :i8)
          (let [^bytes tmp-bytes (byte-array n)]
            (dotimes [i n]
              (aset tmp-bytes i (byte (aget arr i))))
            (MemorySegment/copy tmp-bytes 0 dst-seg ValueLayout/JAVA_BYTE (long 0) (int n)))

          :else
          (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_INT (long 0) (int n))))

      ;; 4. Short array (e.g. bf16)
      (instance? SHORT-ARRAY-CLASS host-data)
      (let [^shorts arr host-data
            n (min elem-count (alength arr))]
        (if (= storage-dt :f32)
          (let [^floats tmp-floats (float-array n)]
            (dotimes [i n]
              (aset tmp-floats i (float (interpret/bf16->f32 (aget arr i)))))
            (MemorySegment/copy tmp-floats 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int n)))
          (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n))))

      ;; 5. Byte array
      (instance? BYTE-ARRAY-CLASS host-data)
      (let [^bytes arr host-data
            n (min elem-count (alength arr))]
        (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_BYTE (long 0) (int n)))

      ;; 6. Double array
      (instance? DOUBLE-ARRAY-CLASS host-data)
      (let [^doubles arr host-data
            n (min elem-count (alength arr))]
        (cond
          (= storage-dt :f32)
          (let [^floats tmp-floats (float-array n)]
            (dotimes [i n]
              (aset tmp-floats i (float (aget arr i))))
            (MemorySegment/copy tmp-floats 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int n)))

          (= storage-dt :bf16)
          (let [^shorts tmp-shorts (short-array n)]
            (dotimes [i n]
              (let [v (aget arr i)]
                ;; Zero-initialized staging array canonicalizes -0.0f (0x8000) to +0.0f (0x0000)
                ;; and avoids per-element conversion overhead on zero-filled KV caches and tensors.
                (when-not (zero? v)
                  (aset tmp-shorts i (f32->bf16-short (float v))))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n)))

          :else
          (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_DOUBLE (long 0) (int n))))

      ;; 7. Long array
      (instance? LONG-ARRAY-CLASS host-data)
      (let [^longs arr host-data
            n (min elem-count (alength arr))]
        (cond
          (= storage-dt :i32)
          (let [^ints tmp-ints (int-array n)]
            (dotimes [i n]
              (aset tmp-ints i (int (aget arr i))))
            (MemorySegment/copy tmp-ints 0 dst-seg ValueLayout/JAVA_INT (long 0) (int n)))

          (= storage-dt :bf16)
          (let [^shorts tmp-shorts (short-array n)]
            (dotimes [i n]
              (let [v (aget arr i)]
                ;; Zero-initialized staging array canonicalizes -0.0f (0x8000) to +0.0f (0x0000)
                ;; and avoids per-element conversion overhead on zero-filled KV caches and tensors.
                (when-not (zero? v)
                  (aset tmp-shorts i (f32->bf16-short (float v))))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n)))

          :else
          (MemorySegment/copy arr 0 dst-seg ValueLayout/JAVA_LONG (long 0) (int n))))

      ;; 8. Interpreter-style tensor map {:data ...}
      (and (map? host-data) (contains? host-data :data))
      (populate-host-segment! dst-seg (:data host-data) elem-count (or (:dtype host-data) orig-dtype) storage-dt)

      ;; 9. Sequential Clojure collection
      (sequential? host-data)
      (let [v (vec host-data)
            n (min elem-count (count v))]
        (cond
          (= storage-dt :i32)
          (let [^ints tmp-ints (int-array n)]
            (dotimes [i n]
              (aset tmp-ints i (int (nth v i))))
            (MemorySegment/copy tmp-ints 0 dst-seg ValueLayout/JAVA_INT (long 0) (int n)))

          (= storage-dt :bf16)
          (let [^shorts tmp-shorts (short-array n)]
            (dotimes [i n]
              (let [val (nth v i)]
                (when-not (and (number? val) (zero? val))
                  (aset tmp-shorts i (f32->bf16-short (float val))))))
            (MemorySegment/copy tmp-shorts 0 dst-seg ValueLayout/JAVA_SHORT (long 0) (int n)))

          (= storage-dt :i8)
          (let [^bytes tmp-bytes (byte-array n)]
            (dotimes [i n]
              (aset tmp-bytes i (byte (nth v i))))
            (MemorySegment/copy tmp-bytes 0 dst-seg ValueLayout/JAVA_BYTE (long 0) (int n)))

          :else
          (let [^floats tmp-floats (float-array n)]
            (dotimes [i n]
              (aset tmp-floats i (float (nth v i))))
            (MemorySegment/copy tmp-floats 0 dst-seg ValueLayout/JAVA_FLOAT (long 0) (int n)))))

      :else
      (throw (ex-info "Unsupported host-data type in uop.runtime/host->device"
                      {:type (class host-data) :dtype orig-dtype})))))

(defn host->device
  "Transfers `host-data` into a UOp device buffer (`:cpu` off-heap `MemorySegment`, `:intel` OpenCL `cl_mem`, or `:rocm` VRAM pointer)."
  [ctx host-data shape dtype]
  (if (uop-buffer? host-data)
    host-data
    (let [target (or (:uop-target ctx) :cpu)
          storage-dt (or dtype :f32)
          elem-count (long (reduce * 1 shape))
          byte-size (max 8 (* elem-count (dtype-byte-size storage-dt)))]
      ;; Fast path on CPU if `host-data` is already an aligned off-heap MemorySegment of matching dtype
      (if (and (= target :cpu)
               (instance? MemorySegment host-data)
               (= (or dtype :f32) storage-dt)
               (>= (.byteSize ^MemorySegment host-data) (* elem-count (dtype-byte-size storage-dt))))
        {:uop-buffer? true
         :target :cpu
         :dtype storage-dt
         :orig-dtype storage-dt
         :shape (vec shape)
         :size elem-count
         :byte-size (.byteSize ^MemorySegment host-data)
         :ptr ^MemorySegment host-data
         :owned? false}
        ;; Fast zero-copy unified-memory path on Intel Arc iGPU if `host-data` is already an off-heap MemorySegment (e.g. mmap safetensors!)
        ;; If CL_MEM_USE_HOST_PTR fails on a read-only FileChannel mmap page (e.g. CL_OUT_OF_HOST_MEMORY = -6),
        ;; falls back cleanly to standard device buffer allocation + direct HtoD copy from the MemorySegment.
        (if-let [zero-copy-intel-buf
                 (when (and (= target :intel)
                            (instance? MemorySegment host-data)
                            (= (or dtype :f32) storage-dt)
                            (>= (.byteSize ^MemorySegment host-data) (* elem-count (dtype-byte-size storage-dt))))
                   (let [cl (or (:opencl ctx) (init-opencl-bindings!))
                         ^MethodHandle clCreateBuffer (:clCreateBuffer cl)
                         cl-ctx (:context-handle cl)]
                     (with-open [tmp (Arena/ofConfined)]
                       (let [err-slot (.allocate tmp ValueLayout/JAVA_INT)
                             flags (bit-or CL_MEM_READ_WRITE CL_MEM_USE_HOST_PTR)
                             cl-mem ^MemorySegment (.invokeWithArguments clCreateBuffer
                                                                         (into-array Object [cl-ctx (long flags)
                                                                                             (long (* elem-count (dtype-byte-size storage-dt)))
                                                                                             ^MemorySegment host-data err-slot]))
                             rc (.get err-slot ValueLayout/JAVA_INT 0)]
                         (when (zero? rc)
                           {:uop-buffer? true
                            :target :intel
                            :dtype storage-dt
                            :orig-dtype storage-dt
                            :shape (vec shape)
                            :size elem-count
                            :byte-size byte-size
                            :ptr cl-mem
                            :host-registered-seg host-data
                            :owned? true})))))]
          zero-copy-intel-buf
          ;; Fast zero-copy path on ROCm if host-data is a MemorySegment >= 4 GiB: register with hipHostRegister!
          (if (and (= target :rocm)
                   (instance? MemorySegment host-data)
                   (= (or dtype :f32) storage-dt)
                   (>= (.byteSize ^MemorySegment host-data) (* elem-count (dtype-byte-size storage-dt)))
                   (>= byte-size 4294967296))
            (let [hip (or (:hip ctx) (init-hip-bindings!))
                  ^MethodHandle hip-host-reg (:hipHostRegister hip)
                  ^MethodHandle hip-host-get-dev (:hipHostGetDevicePointer hip)]
              (with-open [tmp (Arena/ofConfined)]
                (let [rc-reg (int (.invokeWithArguments hip-host-reg (into-array Object [host-data (long byte-size) (int 2)])))
                      _ (check-hip! rc-reg "hipHostRegister (direct)")
                      dev-ptr-slot (.allocate tmp ValueLayout/ADDRESS)
                      rc-get (int (.invokeWithArguments hip-host-get-dev (into-array Object [dev-ptr-slot host-data (int 0)])))
                      _ (check-hip! rc-get "hipHostGetDevicePointer (direct)")
                      dptr (.get dev-ptr-slot ValueLayout/ADDRESS 0)]
                  {:uop-buffer? true
                   :target :rocm
                   :dtype storage-dt
                   :orig-dtype storage-dt
                   :shape (vec shape)
                   :size elem-count
                   :byte-size byte-size
                   :ptr dptr
                   :host-registered-seg host-data
                   :owned? true})))
            (let [dev-buf (allocate-device-buffer ctx shape storage-dt)]
              (case target
                :rocm
                (let [hip (or (:hip ctx) (init-hip-bindings!))
                      ^MethodHandle hipMemcpy (:hipMemcpy hip)]
                  (if (:host-registered-seg dev-buf)
                    (populate-host-segment! (:host-registered-seg dev-buf) host-data elem-count (or dtype :f32) storage-dt)
                    (if (and (instance? MemorySegment host-data)
                             (= (or dtype :f32) storage-dt)
                             (>= (.byteSize ^MemorySegment host-data) (* elem-count (dtype-byte-size storage-dt))))
                      (let [rc (int (.invokeWithArguments hipMemcpy
                                                          (into-array Object [(:ptr dev-buf)
                                                                              ^MemorySegment host-data
                                                                              (long (* elem-count (dtype-byte-size storage-dt)))
                                                                              (int 1)])))]
                        (check-hip! rc "hipMemcpy(HtoD direct)"))
                      (with-open [staging (Arena/ofConfined)]
                        (let [stage-seg (.allocate staging (long byte-size) 64)
                              _ (populate-host-segment! stage-seg host-data elem-count (or dtype :f32) storage-dt)
                              rc (int (.invokeWithArguments hipMemcpy
                                                            (into-array Object [(:ptr dev-buf)
                                                                                stage-seg
                                                                                (long (* elem-count (dtype-byte-size storage-dt)))
                                                                                (int 1)])))]
                          (check-hip! rc "hipMemcpy(HtoD staged)"))))))

                :nv
                (let [nv (or (:nv ctx) (init-nv-bindings!))
                      ^MethodHandle set-ctx (:cuCtxSetCurrent nv)
                      ^MethodHandle cuMemcpyHtoD (:cuMemcpyHtoD nv)
                      copy-bytes (long (* elem-count (dtype-byte-size storage-dt)))]
                  (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
                  (if (and (instance? MemorySegment host-data)
                           (= (or dtype :f32) storage-dt)
                           (>= (.byteSize ^MemorySegment host-data) copy-bytes))
                    (check-cu! (int (.invokeWithArguments cuMemcpyHtoD
                                                          (into-array Object [(:ptr dev-buf)
                                                                              ^MemorySegment host-data
                                                                              copy-bytes])))
                               "cuMemcpyHtoD_v2 (direct)")
                    (with-open [staging (Arena/ofConfined)]
                      (let [stage-seg (.allocate staging (long byte-size) 64)
                            _ (populate-host-segment! stage-seg host-data elem-count (or dtype :f32) storage-dt)
                            rc (int (.invokeWithArguments cuMemcpyHtoD
                                                          (into-array Object [(:ptr dev-buf)
                                                                              stage-seg
                                                                              copy-bytes])))]
                        (check-cu! rc "cuMemcpyHtoD_v2 (staged)")))))

                :intel
                (let [cl (or (:opencl ctx) (init-opencl-bindings!))
                      ^MethodHandle clEnqueueWriteBuffer (:clEnqueueWriteBuffer cl)
                      cl-queue (:queue-handle cl)
                      copy-bytes (long (* elem-count (dtype-byte-size storage-dt)))]
                  (if (and (instance? MemorySegment host-data)
                           (= (or dtype :f32) storage-dt)
                           (>= (.byteSize ^MemorySegment host-data) copy-bytes))
                    (let [rc (int (.invokeWithArguments clEnqueueWriteBuffer
                                                        (into-array Object [cl-queue
                                                                            (:ptr dev-buf)
                                                                            (int 1)
                                                                            (long 0)
                                                                            (long copy-bytes)
                                                                            ^MemorySegment host-data
                                                                            (int 0)
                                                                            MemorySegment/NULL
                                                                            MemorySegment/NULL])))]
                      (check-cl! rc "clEnqueueWriteBuffer(HtoD direct)"))
                    (with-open [staging (Arena/ofConfined)]
                      (let [stage-seg (.allocate staging (long (max 8 copy-bytes)) 64)
                            _ (populate-host-segment! stage-seg host-data elem-count (or dtype :f32) storage-dt)
                            rc (int (.invokeWithArguments clEnqueueWriteBuffer
                                                          (into-array Object [cl-queue
                                                                              (:ptr dev-buf)
                                                                              (int 1)
                                                                              (long 0)
                                                                              (long (max 8 copy-bytes))
                                                                              stage-seg
                                                                              (int 0)
                                                                              MemorySegment/NULL
                                                                              MemorySegment/NULL])))]
                        (check-cl! rc "clEnqueueWriteBuffer(HtoD staged)")))))

                (populate-host-segment! (:ptr dev-buf) host-data elem-count (or dtype :f32) storage-dt))
              dev-buf)))))))

(defn- segment->floats!
  [^MemorySegment seg ^floats out ^long elem-count dt]
  (cond
    (= dt :i32)
    (let [^ints tmp-ints (int-array elem-count)]
      (MemorySegment/copy seg ValueLayout/JAVA_INT (long 0) tmp-ints 0 (int elem-count))
      (dotimes [i elem-count]
        (aset out (int i) (float (aget tmp-ints i)))))

    (= dt :bf16)
    (let [^shorts tmp-shorts (short-array elem-count)]
      (MemorySegment/copy seg ValueLayout/JAVA_SHORT (long 0) tmp-shorts 0 (int elem-count))
      (dotimes [i elem-count]
        (let [s (int (aget tmp-shorts i))]
          (aset out (int i) (Float/intBitsToFloat (unchecked-int (bit-shift-left (bit-and s 0xffff) 16)))))))

    :else
    (MemorySegment/copy seg ValueLayout/JAVA_FLOAT (long 0) out 0 (int elem-count))))

(defn device->host-floats
  "Transfers `n-elements` (or all elements) from `uop-buf` back to a host `float[]` array."
  (^floats [ctx uop-buf]
   (device->host-floats ctx uop-buf (long (or (:size uop-buf) 0))))
  (^floats [ctx uop-buf ^long n-elements]
   (let [elem-count (min (long (:size uop-buf n-elements)) n-elements)
         dt (:dtype uop-buf :f32)
         ^floats out (float-array elem-count)]
     (case (:target uop-buf)
       :rocm
       (let [hip (or (:hip ctx) (init-hip-bindings!))
             ^MethodHandle hipMemcpy (:hipMemcpy hip)
             byte-len (* elem-count (dtype-byte-size dt))]
         (with-open [staging (Arena/ofConfined)]
           (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                 rc (int (.invokeWithArguments hipMemcpy
                                               (into-array Object [stage-seg
                                                                   (:ptr uop-buf)
                                                                   (long byte-len)
                                                                   (int 2)])))]
             (check-hip! rc "hipMemcpy(DtoH)")
             (segment->floats! stage-seg out elem-count dt))))

       :nv
       (let [nv (or (:nv ctx) (init-nv-bindings!))
             ^MethodHandle set-ctx (:cuCtxSetCurrent nv)
             ^MethodHandle cuMemcpyDtoH (:cuMemcpyDtoH nv)
             byte-len (* elem-count (dtype-byte-size dt))]
         (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
         (with-open [staging (Arena/ofConfined)]
           (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                 rc (int (.invokeWithArguments cuMemcpyDtoH
                                               (into-array Object [stage-seg
                                                                   (:ptr uop-buf)
                                                                   (long byte-len)])))]
             (check-cu! rc "cuMemcpyDtoH_v2")
             (segment->floats! stage-seg out elem-count dt))))

       :intel
       (let [cl (or (:opencl ctx) (init-opencl-bindings!))
             ^MethodHandle clEnqueueReadBuffer (:clEnqueueReadBuffer cl)
             cl-queue (:queue-handle cl)
             byte-len (* elem-count (dtype-byte-size dt))]
         (with-open [staging (Arena/ofConfined)]
           (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                 rc (int (.invokeWithArguments clEnqueueReadBuffer
                                               (into-array Object [cl-queue
                                                                   (:ptr uop-buf)
                                                                   (int 1)
                                                                   (long 0)
                                                                   (long (max 8 byte-len))
                                                                   stage-seg
                                                                   (int 0)
                                                                   MemorySegment/NULL
                                                                   MemorySegment/NULL])))]
             (check-cl! rc "clEnqueueReadBuffer(DtoH)")
             (segment->floats! stage-seg out elem-count dt))))

       (let [^MemorySegment seg (:ptr uop-buf)]
         (segment->floats! seg out elem-count dt)))
     out)))

(defn device->host-ints
  "Transfers `n-elements` from `uop-buf` back to a host `int[]` array."
  ^ints [ctx uop-buf ^long n-elements]
  (let [elem-count (min (long (:size uop-buf n-elements)) n-elements)
        out (int-array elem-count)]
    (case (:target uop-buf)
      :rocm
      (let [hip (or (:hip ctx) (init-hip-bindings!))
            ^MethodHandle hipMemcpy (:hipMemcpy hip)
            byte-len (* elem-count 4)]
        (with-open [staging (Arena/ofConfined)]
          (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                rc (int (.invokeWithArguments hipMemcpy
                                              (into-array Object [stage-seg
                                                                  (:ptr uop-buf)
                                                                  (long byte-len)
                                                                  (int 2)])))]
            (check-hip! rc "hipMemcpy(DtoH int)")
            (MemorySegment/copy stage-seg ValueLayout/JAVA_INT 0 out 0 (int elem-count)))))

      :nv
      (let [nv (or (:nv ctx) (init-nv-bindings!))
            ^MethodHandle set-ctx (:cuCtxSetCurrent nv)
            ^MethodHandle cuMemcpyDtoH (:cuMemcpyDtoH nv)
            byte-len (* elem-count 4)]
        (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
        (with-open [staging (Arena/ofConfined)]
          (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                rc (int (.invokeWithArguments cuMemcpyDtoH
                                              (into-array Object [stage-seg
                                                                  (:ptr uop-buf)
                                                                  (long byte-len)])))]
            (check-cu! rc "cuMemcpyDtoH_v2 (int)")
            (MemorySegment/copy stage-seg ValueLayout/JAVA_INT 0 out 0 (int elem-count)))))

      :intel
      (let [cl (or (:opencl ctx) (init-opencl-bindings!))
            ^MethodHandle clEnqueueReadBuffer (:clEnqueueReadBuffer cl)
            cl-queue (:queue-handle cl)
            byte-len (* elem-count 4)]
        (with-open [staging (Arena/ofConfined)]
          (let [stage-seg (.allocate staging (long (max 8 byte-len)) 64)
                rc (int (.invokeWithArguments clEnqueueReadBuffer
                                              (into-array Object [cl-queue
                                                                  (:ptr uop-buf)
                                                                  (int 1)
                                                                  (long 0)
                                                                  (long (max 8 byte-len))
                                                                  stage-seg
                                                                  (int 0)
                                                                  MemorySegment/NULL
                                                                  MemorySegment/NULL])))]
            (check-cl! rc "clEnqueueReadBuffer(DtoH int)")
            (MemorySegment/copy stage-seg ValueLayout/JAVA_INT 0 out 0 (int elem-count)))))

      (let [^MemorySegment seg (:ptr uop-buf)]
        (MemorySegment/copy seg ValueLayout/JAVA_INT 0 out 0 (int elem-count))))
    out))

;; -----------------------------------------------------------------------------
;; 4. Native Code Compilation & Disk Caching (GCC for CPU, HIPRTC for ROCm)
;; -----------------------------------------------------------------------------

(defonce ^:private compiled-module-cache (ConcurrentHashMap.))

(defn- compile-cpu-module!
  "Compiles a batched C99 translation unit containing all unique kernels for a schedule
   into a shared library `.so` via `gcc`, caching the `.so` in `~/.cache/clj_einsum/uop/`."
  [unique-rendered-kernels]
  (let [sb (StringBuilder.)
        _ (.append sb "// Generated by clj-einsum UOp Batched C99 Module\n")
        _ (.append sb "#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n\n")
        _ (.append sb "static inline float bf16_to_f32(unsigned short x) {\n  union { unsigned int u; float f; } v;\n  v.u = ((unsigned int)x) << 16;\n  return v.f;\n}\n")
        _ (.append sb "static inline unsigned short f32_to_bf16(float x) {\n  union { float f; unsigned int u; } v;\n  v.f = x;\n  return (unsigned short)((v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16);\n}\n\n")
        _ (doseq [rk unique-rendered-kernels]
            (.append sb (:canonical-body rk))
            (.append sb "\n"))
        full-src (.toString sb)
        mod-hash (subs (sha256-hex full-src) 0 24)]
    (or (.get compiled-module-cache mod-hash)
        (let [cache-dir (ensure-cache-dir!)
              so-file (io/file cache-dir (str "libuop_" mod-hash ".so"))]
          (when-not (.exists so-file)
            (let [tmp-c (io/file cache-dir (str "tmp_" mod-hash "_" (System/nanoTime) ".c"))
                  tmp-so (io/file cache-dir (str "tmp_" mod-hash "_" (System/nanoTime) ".so"))]
              (spit tmp-c full-src)
              (let [res (sh/sh "gcc" "-std=c99" "-O3" "-march=native" "-fno-math-errno" "-fno-trapping-math" "-shared" "-fPIC"
                               (.getAbsolutePath tmp-c) "-lm" "-o" (.getAbsolutePath tmp-so))]
                (.delete tmp-c)
                (when-not (zero? (:exit res))
                  (.delete tmp-so)
                  (throw (ex-info (str "UOp C99 gcc compilation failed: " (:err res))
                                  {:exit (:exit res) :err (:err res) :source full-src})))
                (Files/move (.toPath tmp-so) (.toPath so-file)
                            (into-array java.nio.file.CopyOption [StandardCopyOption/REPLACE_EXISTING])))))
          (let [lib-arena (Arena/ofShared)
                lookup (SymbolLookup/libraryLookup (.getAbsolutePath so-file) lib-arena)
                linker (Linker/nativeLinker)
                desc (FunctionDescriptor/ofVoid (into-array MemoryLayout [ValueLayout/ADDRESS]))
                fn-handles (into {}
                                 (map (fn [{:keys [canonical-fn-name]}]
                                        (let [opt (.find lookup canonical-fn-name)]
                                          (when-not (.isPresent opt)
                                            (throw (ex-info (str "Symbol not found in UOp CPU module: " canonical-fn-name)
                                                            {:symbol canonical-fn-name :so (.getAbsolutePath so-file)})))
                                          [canonical-fn-name
                                           (.downcallHandle linker ^MemorySegment (.get opt) desc (make-array Linker$Option 0))]))
                                      unique-rendered-kernels))
                mod-entry {:target :cpu
                           :hash mod-hash
                           :so-path (.getAbsolutePath so-file)
                           :arena lib-arena
                           :fn-handles fn-handles}]
            (.put compiled-module-cache mod-hash mod-entry)
            mod-entry)))))

(defn compile-rocm-module!
  "Compiles a batched HIP C++ translation unit containing all unique kernels for a schedule
   into an HSACO code object via `libhiprtc.so` (cached on disk in `~/.cache/clj_einsum/uop/`),
   loads it via `hipModuleLoadData`, and resolves `hipFunction_t` handles."
  [ctx unique-rendered-kernels]
  (let [hip (or (:hip ctx) (init-hip-bindings!))
        arch (or (:arch hip) "gfx1100")
        sb (StringBuilder.)
        _ (.append sb "// Generated by clj-einsum UOp Batched HIP Module\n")
        _ (.append sb "#ifndef INFINITY\n#define INFINITY (1.0f/0.0f)\n#endif\n\n")
        _ (.append sb "typedef short __attribute__((ext_vector_type(16))) short16;\n")
        _ (.append sb "typedef float __attribute__((ext_vector_type(8))) float8;\n\n")
        _ (.append sb "static inline __device__ float8 rdna3_wmma_bf16_16x16x16(short16 a, short16 b, float8 c) {\n")
        _ (.append sb "  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);\n")
        _ (.append sb "}\n\n")
        _ (.append sb "static inline __device__ __host__ float bf16_to_f32(unsigned short x) {\n  union { unsigned int u; float f; } v;\n  v.u = ((unsigned int)x) << 16;\n  return v.f;\n}\n")
        _ (.append sb "static inline __device__ __host__ unsigned short f32_to_bf16(float x) {\n  union { float f; unsigned int u; } v;\n  v.f = x;\n  return (unsigned short)((v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16);\n}\n\n")
        _ (doseq [rk unique-rendered-kernels]
            (.append sb (:canonical-body rk))
            (.append sb "\n"))
        full-src (.toString sb)
        mod-hash (subs (sha256-hex (str arch ":" full-src)) 0 24)]
    (or (.get compiled-module-cache mod-hash)
        (let [cache-dir (ensure-cache-dir!)
              hsaco-file (io/file cache-dir (str "uop_" arch "_" mod-hash ".hsaco"))
              ^bytes hsaco-bytes
              (if (.exists hsaco-file)
                (Files/readAllBytes (.toPath hsaco-file))
                (with-open [arena (Arena/ofConfined)]
                  (let [^MethodHandle hiprtcCreateProgram (:hiprtcCreateProgram hip)
                        ^MethodHandle hiprtcCompileProgram (:hiprtcCompileProgram hip)
                        ^MethodHandle hiprtcGetProgramLogSize (:hiprtcGetProgramLogSize hip)
                        ^MethodHandle hiprtcGetProgramLog (:hiprtcGetProgramLog hip)
                        ^MethodHandle hiprtcGetCodeSize (:hiprtcGetCodeSize hip)
                        ^MethodHandle hiprtcGetCode (:hiprtcGetCode hip)
                        ^MethodHandle hiprtcDestroyProgram (:hiprtcDestroyProgram hip)
                        prog-slot (.allocate arena ValueLayout/ADDRESS)
                        src-seg (.allocateFrom arena full-src)
                        name-seg (.allocateFrom arena (str "uop_" mod-hash ".cu"))
                        rc-create (int (.invokeWithArguments hiprtcCreateProgram
                                                             (into-array Object [prog-slot src-seg name-seg (int 0)
                                                                                 MemorySegment/NULL MemorySegment/NULL])))
                        _ (check-hip! rc-create "hiprtcCreateProgram")
                        prog (.get prog-slot ValueLayout/ADDRESS 0)
                        opts [(str "--offload-arch=" arch) "-O3" "-fno-math-errno" "-fno-trapping-math"]
                        opts-seg (.allocate arena ValueLayout/ADDRESS (count opts))]
                    (doseq [[idx opt-str] (map-indexed vector opts)]
                      (.setAtIndex opts-seg ValueLayout/ADDRESS (long idx) (.allocateFrom arena ^String opt-str)))
                    (let [rc-comp (int (.invokeWithArguments hiprtcCompileProgram
                                                             (into-array Object [prog (int (count opts)) opts-seg])))]
                      (when-not (zero? rc-comp)
                        (let [log-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                              _ (.invokeWithArguments hiprtcGetProgramLogSize (into-array Object [prog log-sz-slot]))
                              log-sz (.get log-sz-slot ValueLayout/JAVA_LONG 0)
                              log-seg (.allocate arena (inc (max 1 log-sz)))
                              _ (.invokeWithArguments hiprtcGetProgramLog (into-array Object [prog log-seg]))
                              log-bytes (byte-array (int log-sz))
                              _ (MemorySegment/copy log-seg ValueLayout/JAVA_BYTE 0 log-bytes 0 (int log-sz))
                              log-str (String. log-bytes java.nio.charset.StandardCharsets/UTF_8)]
                          (.invokeWithArguments hiprtcDestroyProgram (into-array Object [prog-slot]))
                          (throw (ex-info (str "HIPRTC kernel compilation failed:\n" log-str)
                                          {:rc rc-comp :log log-str :source full-src}))))
                      (let [code-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                            rc-sz (int (.invokeWithArguments hiprtcGetCodeSize (into-array Object [prog code-sz-slot])))
                            _ (check-hip! rc-sz "hiprtcGetCodeSize")
                            code-sz (.get code-sz-slot ValueLayout/JAVA_LONG 0)
                            code-seg (.allocate arena code-sz)
                            rc-code (int (.invokeWithArguments hiprtcGetCode (into-array Object [prog code-seg])))
                            _ (check-hip! rc-code "hiprtcGetCode")
                            _ (.invokeWithArguments hiprtcDestroyProgram (into-array Object [prog-slot]))
                            bytes-arr (byte-array code-sz)]
                        (MemorySegment/copy code-seg ValueLayout/JAVA_BYTE 0 bytes-arr 0 (int code-sz))
                        (let [tmp-hsaco (io/file cache-dir (str "tmp_" mod-hash "_" (System/nanoTime) ".hsaco"))]
                          (Files/write (.toPath tmp-hsaco) bytes-arr (make-array java.nio.file.OpenOption 0))
                          (Files/move (.toPath tmp-hsaco) (.toPath hsaco-file)
                                      (into-array java.nio.file.CopyOption [StandardCopyOption/REPLACE_EXISTING])))
                        bytes-arr)))))]
          (with-open [arena (Arena/ofConfined)]
            (let [^MethodHandle hipModuleLoadData (:hipModuleLoadData hip)
                  ^MethodHandle hipModuleGetFunction (:hipModuleGetFunction hip)
                  image-seg (.allocate arena (alength hsaco-bytes) 64)
                  _ (MemorySegment/copy hsaco-bytes 0 image-seg ValueLayout/JAVA_BYTE 0 (alength hsaco-bytes))
                  mod-slot (.allocate arena ValueLayout/ADDRESS)
                  rc-load (int (.invokeWithArguments hipModuleLoadData (into-array Object [mod-slot image-seg])))
                  _ (check-hip! rc-load "hipModuleLoadData")
                  mod-handle (.get mod-slot ValueLayout/ADDRESS 0)
                  fn-handles (into {}
                                   (map (fn [{:keys [canonical-fn-name]}]
                                          (let [fn-slot (.allocate arena ValueLayout/ADDRESS)
                                                fn-name-seg (.allocateFrom arena ^String canonical-fn-name)
                                                rc-fn (int (.invokeWithArguments hipModuleGetFunction
                                                                                 (into-array Object [fn-slot mod-handle fn-name-seg])))]
                                            (check-hip! rc-fn (str "hipModuleGetFunction(" canonical-fn-name ")"))
                                            [canonical-fn-name (.get fn-slot ValueLayout/ADDRESS 0)]))
                                        unique-rendered-kernels))
                  mod-entry {:target :rocm
                             :hash mod-hash
                             :hsaco-path (.getAbsolutePath hsaco-file)
                             :module-handle mod-handle
                             :fn-handles fn-handles}]
              (.put compiled-module-cache mod-hash mod-entry)
              mod-entry))))))

(defn compile-nv-module!
  "Compiles a batched CUDA C translation unit containing all unique kernels for a schedule
   into PTX via `libnvrtc.so.13` (cached on disk in `~/.cache/clj_einsum/uop/`), loads it via
   `cuModuleLoadDataEx` with `CU_JIT_ERROR_LOG_BUFFER`, and resolves `CUfunction` handles."
  [ctx unique-rendered-kernels]
  (let [nv (ensure-nv-ctx! (or (:nv ctx) (init-nv-bindings!)))
        arch (or (:arch nv) "sm_75")
        arch-flag (or (:arch-flag nv) "--gpu-architecture=compute_75")
        sb (StringBuilder.)
        _ (.append sb "// Generated by clj-einsum UOp Batched NV Module (:uop-nv, libcuda + NVRTC -> PTX)\n")
        _ (.append sb "#ifndef INFINITY\n#define INFINITY (1.0f/0.0f)\n#endif\n\n")
        _ (.append sb render/nv-bf16-helpers-c)
        _ (doseq [rk unique-rendered-kernels]
            (.append sb (:canonical-body rk))
            (.append sb "\n"))
        full-src (.toString sb)
        mod-hash (subs (sha256-hex (str "nv:" arch ":" full-src)) 0 24)]
    (or (.get compiled-module-cache mod-hash)
        (let [cache-dir (ensure-cache-dir!)
              ptx-file (io/file cache-dir (str "uop_" arch "_" mod-hash ".ptx"))
              compile-nvrtc!
              (fn []
                (with-open [arena (Arena/ofConfined)]
                  (let [^MethodHandle nvrtcCreateProgram (:nvrtcCreateProgram nv)
                        ^MethodHandle nvrtcCompileProgram (:nvrtcCompileProgram nv)
                        ^MethodHandle nvrtcGetProgramLogSize (:nvrtcGetProgramLogSize nv)
                        ^MethodHandle nvrtcGetProgramLog (:nvrtcGetProgramLog nv)
                        ^MethodHandle nvrtcGetPTXSize (:nvrtcGetPTXSize nv)
                        ^MethodHandle nvrtcGetPTX (:nvrtcGetPTX nv)
                        ^MethodHandle nvrtcDestroyProgram (:nvrtcDestroyProgram nv)
                        prog-slot (.allocate arena ValueLayout/ADDRESS)
                        src-seg (.allocateFrom arena full-src)
                        name-seg (.allocateFrom arena (str "uop_" mod-hash ".cu"))
                        rc-create (int (.invokeWithArguments nvrtcCreateProgram
                                                             (into-array Object [prog-slot src-seg name-seg (int 0)
                                                                                 MemorySegment/NULL MemorySegment/NULL])))
                        _ (check-nvrtc! rc-create "nvrtcCreateProgram")
                        prog (.get prog-slot ValueLayout/ADDRESS 0)
                        opts [arch-flag "--use_fast_math"]
                        opts-seg (.allocate arena ValueLayout/ADDRESS (count opts))]
                    (doseq [[idx opt-str] (map-indexed vector opts)]
                      (.setAtIndex opts-seg ValueLayout/ADDRESS (long idx) (.allocateFrom arena ^String opt-str)))
                    (let [rc-comp (int (.invokeWithArguments nvrtcCompileProgram
                                                             (into-array Object [prog (int (count opts)) opts-seg])))]
                      (when-not (zero? rc-comp)
                        (let [log-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                              _ (.invokeWithArguments nvrtcGetProgramLogSize (into-array Object [prog log-sz-slot]))
                              log-sz (.get log-sz-slot ValueLayout/JAVA_LONG 0)
                              log-seg (.allocate arena (inc (max 1 log-sz)))
                              _ (.invokeWithArguments nvrtcGetProgramLog (into-array Object [prog log-seg]))
                              log-bytes (byte-array (int log-sz))
                              _ (MemorySegment/copy log-seg ValueLayout/JAVA_BYTE 0 log-bytes 0 (int log-sz))
                              log-str (String. log-bytes java.nio.charset.StandardCharsets/UTF_8)]
                          (.invokeWithArguments nvrtcDestroyProgram (into-array Object [prog-slot]))
                          (check-nvrtc! rc-comp "nvrtcCompileProgram" log-str)))
                      (let [ptx-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                            rc-sz (int (.invokeWithArguments nvrtcGetPTXSize (into-array Object [prog ptx-sz-slot])))
                            _ (check-nvrtc! rc-sz "nvrtcGetPTXSize")
                            ptx-sz (.get ptx-sz-slot ValueLayout/JAVA_LONG 0)
                            ptx-seg (.allocate arena ptx-sz)
                            rc-ptx (int (.invokeWithArguments nvrtcGetPTX (into-array Object [prog ptx-seg])))
                            _ (check-nvrtc! rc-ptx "nvrtcGetPTX")
                            _ (.invokeWithArguments nvrtcDestroyProgram (into-array Object [prog-slot]))
                            bytes-arr (byte-array ptx-sz)]
                        (MemorySegment/copy ptx-seg ValueLayout/JAVA_BYTE 0 bytes-arr 0 (int ptx-sz))
                        (let [tmp-ptx (io/file cache-dir (str "tmp_" mod-hash "_" (System/nanoTime) ".ptx"))]
                          (try
                            (Files/write (.toPath tmp-ptx) bytes-arr (make-array java.nio.file.OpenOption 0))
                            (Files/move (.toPath tmp-ptx) (.toPath ptx-file)
                                        (into-array java.nio.file.CopyOption [StandardCopyOption/REPLACE_EXISTING]))
                            (catch Throwable t
                              (try (Files/deleteIfExists (.toPath tmp-ptx)) (catch Throwable _ nil))
                              (throw t))))
                        bytes-arr)))))
              load-ptx!
              (fn [^bytes ptx-bytes]
                (with-open [arena (Arena/ofConfined)]
                  (let [^MethodHandle cuModuleLoadDataEx (:cuModuleLoadDataEx nv)
                        ^MethodHandle cuModuleGetFunction (:cuModuleGetFunction nv)
                        image-seg (.allocate arena (inc (alength ptx-bytes)) 64)
                        _ (MemorySegment/copy ptx-bytes 0 image-seg ValueLayout/JAVA_BYTE 0 (alength ptx-bytes))
                        _ (.set image-seg ValueLayout/JAVA_BYTE (long (alength ptx-bytes)) (byte 0))
                        jit-log-cap 16384
                        jit-log-seg (.allocate arena (long jit-log-cap))
                        _ (.fill jit-log-seg (byte 0))
                        opts-arr (.allocate arena ValueLayout/JAVA_INT 2)
                        _ (.setAtIndex opts-arr ValueLayout/JAVA_INT 0 CU_JIT_ERROR_LOG_BUFFER)
                        _ (.setAtIndex opts-arr ValueLayout/JAVA_INT 1 CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
                        opt-vals (.allocate arena ValueLayout/ADDRESS 2)
                        _ (.setAtIndex opt-vals ValueLayout/ADDRESS 0 jit-log-seg)
                        _ (.setAtIndex opt-vals ValueLayout/ADDRESS 1 (MemorySegment/ofAddress (long jit-log-cap)))
                        mod-slot (.allocate arena ValueLayout/ADDRESS)
                        rc-load (int (.invokeWithArguments cuModuleLoadDataEx
                                                           (into-array Object [mod-slot image-seg (int 2) opts-arr opt-vals])))
                        jit-log (when-not (zero? rc-load)
                                  (try (.getString jit-log-seg 0) (catch Throwable _ nil)))
                        _ (check-cu! rc-load "cuModuleLoadDataEx" jit-log)
                        mod-handle (.get mod-slot ValueLayout/ADDRESS 0)
                        fn-handles (into {}
                                         (map (fn [{:keys [canonical-fn-name]}]
                                                (let [fn-slot (.allocate arena ValueLayout/ADDRESS)
                                                      fn-name-seg (.allocateFrom arena ^String canonical-fn-name)
                                                      rc-fn (int (.invokeWithArguments cuModuleGetFunction
                                                                                       (into-array Object [fn-slot mod-handle fn-name-seg])))]
                                                  (check-cu! rc-fn (str "cuModuleGetFunction(" canonical-fn-name ")"))
                                                  [canonical-fn-name (.get fn-slot ValueLayout/ADDRESS 0)]))
                                              unique-rendered-kernels))]
                    {:target :nv
                     :hash mod-hash
                     :ptx-path (.getAbsolutePath ptx-file)
                     :module-handle mod-handle
                     :fn-handles fn-handles})))
              cached-bytes (when (.exists ptx-file)
                             (let [bs (try (Files/readAllBytes (.toPath ptx-file)) (catch Throwable _ nil))]
                               (when (and bs (> (alength ^bytes bs) 16)) bs)))
              mod-entry (if cached-bytes
                          (try
                            (load-ptx! cached-bytes)
                            (catch Throwable _
                              ;; Axiom L2: corrupt/incompatible cached PTX -> evict and recompile once
                              (try (Files/deleteIfExists (.toPath ptx-file)) (catch Throwable _ nil))
                              (load-ptx! (compile-nvrtc!))))
                          (load-ptx! (compile-nvrtc!)))]
          (.put compiled-module-cache mod-hash mod-entry)
          mod-entry))))

(defn compile-intel-module!
  "Compiles a batched OpenCL C 2.0 translation unit containing all unique kernels for a schedule
   into an Intel NEO device binary via `libOpenCL.so.1` (cached on disk in `~/.cache/clj_einsum/uop/`),
   modeled on tinygrad's `CLCompiler` + `CLDevice.function` (`tinygrad/runtime/ops_cl.py`),
   and resolves `cl_kernel` handles."
  [ctx unique-rendered-kernels]
  (let [cl (or (:opencl ctx) (init-opencl-bindings!))
        dev-name (or (:device-name cl) "intel-arc")
        drv-ver (or (:driver-version cl) "neo")
        cl-ctx (:context-handle cl)
        cl-dev (:device-handle cl)
        dev-slot (:device-slot cl)
        sb (StringBuilder.)
        _ (.append sb "// Generated by clj-einsum UOp Batched Intel OpenCL Module (:uop-intel)\n")
        _ (.append sb "#define __constant__ __constant\n")
        _ (.append sb "#define __shared__ __local\n")
        _ (.append sb "#define __syncthreads() barrier(CLK_LOCAL_MEM_FENCE)\n")
        _ (.append sb "#define exp2f(x) exp2((float)(x))\n")
        _ (.append sb "#define log2f(x) log2((float)(x))\n")
        _ (.append sb "#define sinf(x) sin((float)(x))\n")
        _ (.append sb "#define cosf(x) cos((float)(x))\n")
        _ (.append sb "#define sqrtf(x) sqrt((float)(x))\n")
        _ (.append sb "#define truncf(x) trunc((float)(x))\n\n")
        _ (.append sb "static inline float bf16_to_f32(unsigned short x) {\n  union { unsigned int u; float f; } v;\n  v.u = ((unsigned int)x) << 16;\n  return v.f;\n}\n")
        _ (.append sb "static inline unsigned short f32_to_bf16(float x) {\n  union { float f; unsigned int u; } v;\n  v.f = x;\n  return (unsigned short)((v.u + 0x7fffU + ((v.u >> 16) & 1U)) >> 16);\n}\n\n")
        _ (doseq [rk unique-rendered-kernels]
            (.append sb (:canonical-body rk))
            (.append sb "\n"))
        full-src (.toString sb)
        build-opts "-cl-std=CL2.0 -cl-mad-enable -cl-no-signed-zeros"
        mod-hash (subs (sha256-hex (str dev-name ":" drv-ver ":" build-opts ":" full-src)) 0 24)]
    (or (.get compiled-module-cache mod-hash)
        (let [cache-dir (ensure-cache-dir!)
              bin-file (io/file cache-dir (str "uop_intel_" mod-hash ".clbin"))
              ^MethodHandle clCreateProgramWithSource (:clCreateProgramWithSource cl)
              ^MethodHandle clCreateProgramWithBinary (:clCreateProgramWithBinary cl)
              ^MethodHandle clBuildProgram (:clBuildProgram cl)
              ^MethodHandle clGetProgramInfo (:clGetProgramInfo cl)
              ^MethodHandle clGetProgramBuildInfo (:clGetProgramBuildInfo cl)
              ^MethodHandle clCreateKernel (:clCreateKernel cl)]
          (with-open [arena (Arena/ofConfined)]
            (let [err-slot (.allocate arena ValueLayout/JAVA_INT)
                  opts-seg (.allocateFrom arena build-opts)
                  ^MemorySegment prog
                  (if (.exists bin-file)
                    (let [^bytes bin-bytes (Files/readAllBytes (.toPath bin-file))
                          bin-len (alength bin-bytes)
                          bin-seg (.allocate arena bin-len 64)
                          _ (MemorySegment/copy bin-bytes 0 bin-seg ValueLayout/JAVA_BYTE 0 bin-len)
                          len-slot (.allocate arena ValueLayout/JAVA_LONG)
                          _ (.set len-slot ValueLayout/JAVA_LONG 0 (long bin-len))
                          bin-ptr-slot (.allocate arena ValueLayout/ADDRESS)
                          _ (.set bin-ptr-slot ValueLayout/ADDRESS 0 bin-seg)
                          status-slot (.allocate arena ValueLayout/JAVA_INT)
                          p ^MemorySegment (.invokeWithArguments clCreateProgramWithBinary
                                                                 (into-array Object [cl-ctx (int 1) dev-slot len-slot
                                                                                     bin-ptr-slot status-slot err-slot]))
                          rc-create (.get err-slot ValueLayout/JAVA_INT 0)
                          _ (check-cl! rc-create "clCreateProgramWithBinary")
                          rc-build (int (.invokeWithArguments clBuildProgram
                                                              (into-array Object [p (int 1) dev-slot opts-seg
                                                                                  MemorySegment/NULL MemorySegment/NULL])))]
                      (check-cl! rc-build "clBuildProgram(binary)")
                      p)
                    (let [src-seg (.allocateFrom arena full-src)
                          src-ptr-slot (.allocate arena ValueLayout/ADDRESS)
                          _ (.set src-ptr-slot ValueLayout/ADDRESS 0 src-seg)
                          p ^MemorySegment (.invokeWithArguments clCreateProgramWithSource
                                                                 (into-array Object [cl-ctx (int 1) src-ptr-slot
                                                                                     MemorySegment/NULL err-slot]))
                          rc-create (.get err-slot ValueLayout/JAVA_INT 0)
                          _ (check-cl! rc-create "clCreateProgramWithSource")
                          rc-build (int (.invokeWithArguments clBuildProgram
                                                              (into-array Object [p (int 1) dev-slot opts-seg
                                                                                  MemorySegment/NULL MemorySegment/NULL])))]
                      (when-not (zero? rc-build)
                        (let [log-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                              _ (.invokeWithArguments clGetProgramBuildInfo
                                                      (into-array Object [p cl-dev (int CL_PROGRAM_BUILD_LOG)
                                                                          (long 0) MemorySegment/NULL log-sz-slot]))
                              log-sz (max 1 (.get log-sz-slot ValueLayout/JAVA_LONG 0))
                              log-seg (.allocate arena (inc log-sz))
                              _ (.invokeWithArguments clGetProgramBuildInfo
                                                      (into-array Object [p cl-dev (int CL_PROGRAM_BUILD_LOG)
                                                                          (long log-sz) log-seg MemorySegment/NULL]))
                              log-bytes (byte-array (int log-sz))
                              _ (MemorySegment/copy log-seg ValueLayout/JAVA_BYTE 0 log-bytes 0 (int log-sz))
                              log-str (String. log-bytes java.nio.charset.StandardCharsets/UTF_8)]
                          (throw (ex-info (str "Intel OpenCL kernel compilation failed:\n" log-str)
                                          {:rc rc-build :log log-str :source full-src}))))
                      ;; Extract compiled binary and persist to disk cache
                      (let [bin-sz-slot (.allocate arena ValueLayout/JAVA_LONG)
                            rc-sz (int (.invokeWithArguments clGetProgramInfo
                                                             (into-array Object [p (int CL_PROGRAM_BINARY_SIZES)
                                                                                 (long 8) bin-sz-slot MemorySegment/NULL])))
                            bin-sz (if (zero? rc-sz) (.get bin-sz-slot ValueLayout/JAVA_LONG 0) 0)]
                        (when (pos? bin-sz)
                          (let [bin-seg (.allocate arena bin-sz 64)
                                bin-ptr-slot (.allocate arena ValueLayout/ADDRESS)
                                _ (.set bin-ptr-slot ValueLayout/ADDRESS 0 bin-seg)
                                rc-bin (int (.invokeWithArguments clGetProgramInfo
                                                                  (into-array Object [p (int CL_PROGRAM_BINARIES)
                                                                                      (long 8) bin-ptr-slot MemorySegment/NULL])))]
                            (when (zero? rc-bin)
                              (let [bytes-arr (byte-array (int bin-sz))
                                    _ (MemorySegment/copy bin-seg ValueLayout/JAVA_BYTE 0 bytes-arr 0 (int bin-sz))
                                    tmp-bin (io/file cache-dir (str "tmp_intel_" mod-hash "_" (System/nanoTime) ".clbin"))]
                                (Files/write (.toPath tmp-bin) bytes-arr (make-array java.nio.file.OpenOption 0))
                                (Files/move (.toPath tmp-bin) (.toPath bin-file)
                                            (into-array java.nio.file.CopyOption [StandardCopyOption/REPLACE_EXISTING])))))))
                      p))
                  fn-handles (into {}
                                   (map (fn [{:keys [canonical-fn-name]}]
                                          (let [fn-name-seg (.allocateFrom arena ^String canonical-fn-name)
                                                k-handle ^MemorySegment (.invokeWithArguments clCreateKernel
                                                                                              (into-array Object [prog fn-name-seg err-slot]))
                                                rc-k (.get err-slot ValueLayout/JAVA_INT 0)]
                                            (check-cl! rc-k (str "clCreateKernel(" canonical-fn-name ")"))
                                            [canonical-fn-name k-handle]))
                                        unique-rendered-kernels))
                  mod-entry {:target :intel
                             :hash mod-hash
                             :bin-path (.getAbsolutePath bin-file)
                             :program-handle prog
                             :fn-handles fn-handles}]
              (.put compiled-module-cache mod-hash mod-entry)
              mod-entry))))))

;; -----------------------------------------------------------------------------
;; 5. UOp Graph Compilation & High-Throughput Execution
;; -----------------------------------------------------------------------------

(defn init-uop-context!
  "Initializes a UOp backend context for `:uop`, `:uop-cpu`, `:uop-rocm`, `:uop-nv`, `:uop-intel`, or `:uop-webgpu`.
   For generic `:uop`, auto-selection priority is deterministic: `:rocm` -> `:nv` -> `:intel` -> `:cpu` (Axiom L1)."
  ([target]
   (init-uop-context! target {}))
  ([target opts]
   (let [hip (when (contains? #{:uop :uop-rocm} target)
               (init-hip-bindings!))
         nv (when (or (contains? #{:uop-nv :nv :cuda} target)
                      (and (= target :uop) (not (:available? hip))))
              (init-nv-bindings!))
         opencl (when (or (contains? #{:uop-intel :intel :opencl} target)
                          (and (= target :uop) (not (:available? hip)) (not (:available? nv))))
                  (init-opencl-bindings!))
         uop-target (cond
                      (contains? #{:uop-webgpu :webgpu} target) :webgpu
                      (= target :uop-cpu) :cpu
                      (contains? #{:uop-nv :nv :cuda} target)
                      (if (:available? nv)
                        :nv
                        (throw (ex-info "Requested :uop-nv backend, but NVIDIA Driver API (libcuda.so.1) / NVRTC is unavailable"
                                        {:nv (or nv @nv-runtime-state)})))
                      (contains? #{:uop-intel :intel :opencl} target)
                      (if (:available? opencl)
                        :intel
                        (throw (ex-info "Requested :uop-intel backend, but Intel OpenCL GPU runtime is unavailable"
                                        {:opencl opencl})))
                      (= target :uop-rocm) (if (:available? hip)
                                             :rocm
                                             (throw (ex-info "Requested :uop-rocm backend, but ROCm HIP/HIPRTC is unavailable"
                                                             {:hip hip})))
                      (= target :uop) (cond
                                        (:available? hip) :rocm
                                        (:available? nv) :nv
                                        (:available? opencl) :intel
                                        :else :cpu)
                      :else :cpu)
         platform (case uop-target
                    :rocm (str "uop-rocm:" (:arch hip "gfx1100"))
                    :nv (str "uop-nv:" (:arch nv "sm_75") ":" (:device-name nv "NVIDIA GPU"))
                    :intel (str "uop-intel:opencl:" (:arch opencl "xe2-lpg") ":" (:device-name opencl "Intel Arc Graphics"))
                    :webgpu "uop-webgpu:wgsl"
                    "uop-cpu:c99")
         ctx {:backend :uop
              :target target
              :uop-target uop-target
              :platform platform
              :hip hip
              :nv nv
              :opencl opencl
              :client nil
              :opts opts
              :destroy-fn destroy-buffer!}]
     ctx)))

(def init-uop-context init-uop-context!)

(defn compile-uop-executable
  "Compiles a Tensor Logic AST (or pre-lowered UOp graph) into a native `UOpExecutable`
   with deduplicated native kernels and pre-allocated intermediate stage buffers."
  ([ctx graph]
   (compile-uop-executable ctx (or (:name graph) "uop_graph") (:invars graph) graph (:outvars graph)))
  ([ctx name-str in-spec ast out-spec]
   (let [uop-target (or (:uop-target ctx) :cpu)
         uop-graph (if (and (map? ast) (contains? ast :outputs))
                     ast
                     (uop-lower/ast->uop-graph name-str in-spec ast out-spec))
         sched (schedule/schedule-graph uop-graph)
         opt-kernels (vec (pmap #(opt/optimize-kernel % {:target uop-target}) (:kernels sched)))
         rendered-kernels (vec (pmap #(render/render-kernel % {:target uop-target}) opt-kernels))
         unique-kernels (->> rendered-kernels
                             (reduce (fn [[seen acc] rk]
                                       (if (contains? seen (:canonical-fn-name rk))
                                         [seen acc]
                                         [(conj seen (:canonical-fn-name rk)) (conj acc rk)]))
                                     [#{} []])
                             second)
         compiled-mod (case uop-target
                        :rocm (compile-rocm-module! ctx unique-kernels)
                        :nv (compile-nv-module! ctx unique-kernels)
                        :intel (compile-intel-module! ctx unique-kernels)
                        (compile-cpu-module! unique-kernels))
         fn-handles (:fn-handles compiled-mod)
        ;; Pre-allocate intermediate stage buffers once per executable for zero-allocation step execution
         intermediate-buffers (into {}
                                    (keep (fn [[slot buf-info]]
                                            (when (= :intermediate (:role buf-info))
                                              [slot (allocate-device-buffer ctx (:shape buf-info) (:dtype buf-info))]))
                                          (:buffers sched)))
        ;; Pre-allocate 2 sets of output buffers (ping-pong) for zero-allocation step execution
         output-pool [(into {}
                            (map (fn [[_out-kw slot]]
                                   (let [b-info (get (:buffers sched) slot)]
                                     [slot (assoc (allocate-device-buffer ctx (:shape b-info) (:dtype b-info))
                                                  :owned? false)]))
                                 (:output-slots sched)))
                      (into {}
                            (map (fn [[_out-kw slot]]
                                   (let [b-info (get (:buffers sched) slot)]
                                     [slot (assoc (allocate-device-buffer ctx (:shape b-info) (:dtype b-info))
                                                  :owned? false)]))
                                 (:output-slots sched)))]
         exec-turn (atom 0)
         num-slots (inc (long (reduce max 0 (keys (:buffers sched)))))
         slot-ptrs (make-array MemorySegment num-slots)
        ;; Pre-allocate native argument pointer tables per kernel in a shared arena
         exec-arena (Arena/ofShared)
         prepared-kernels (mapv (fn [rk]
                                  (let [slots (:buffer-slots rk)
                                        n-args (count slots)
                                        slot-arr (int-array slots)
                                        [gx gy gz] (:global-size rk)
                                        [lx ly lz] (:local-size rk)
                                        fn-handle (get fn-handles (:canonical-fn-name rk))
                                       ;; arg-vals holds the actual buffer pointers (void* / hipDeviceptr_t / cl_mem)
                                        arg-vals-seg (.allocate exec-arena ValueLayout/ADDRESS n-args)
                                       ;; kernel-params holds pointers TO each entry in arg-vals-seg (for hipModuleLaunchKernel)
                                        kernel-params-seg (.allocate exec-arena ValueLayout/ADDRESS n-args)
                                        cl-global-seg (when (= uop-target :intel)
                                                        (let [seg (.allocate exec-arena ValueLayout/JAVA_LONG 3)]
                                                          (.setAtIndex seg ValueLayout/JAVA_LONG 0 (* (long gx) (long lx)))
                                                          (.setAtIndex seg ValueLayout/JAVA_LONG 1 (* (long gy) (long ly)))
                                                          (.setAtIndex seg ValueLayout/JAVA_LONG 2 (* (long gz) (long lz)))
                                                          seg))
                                        cl-local-seg (when (= uop-target :intel)
                                                       (let [seg (.allocate exec-arena ValueLayout/JAVA_LONG 3)]
                                                         (.setAtIndex seg ValueLayout/JAVA_LONG 0 (long lx))
                                                         (.setAtIndex seg ValueLayout/JAVA_LONG 1 (long ly))
                                                         (.setAtIndex seg ValueLayout/JAVA_LONG 2 (long lz))
                                                         seg))
                                        launch-args (case uop-target
                                                      (:rocm :nv)
                                                      (object-array [fn-handle
                                                                     (int gx) (int gy) (int gz)
                                                                     (int lx) (int ly) (int lz)
                                                                     (int 0)
                                                                     MemorySegment/NULL
                                                                     kernel-params-seg
                                                                     MemorySegment/NULL])
                                                      :intel
                                                      (let [cl (or (:opencl ctx) (init-opencl-bindings!))]
                                                        (object-array [(:queue-handle cl)
                                                                       fn-handle
                                                                       (int 3)
                                                                       MemorySegment/NULL
                                                                       cl-global-seg
                                                                       cl-local-seg
                                                                       (int 0)
                                                                       MemorySegment/NULL
                                                                       MemorySegment/NULL]))
                                                      nil)
                                        cpu-launch-args (when (= uop-target :cpu)
                                                          (object-array [arg-vals-seg]))]
                                    (dotimes [i n-args]
                                      (.setAtIndex kernel-params-seg ValueLayout/ADDRESS (long i)
                                                   (.asSlice arg-vals-seg (* i 8) 8)))
                                    (assoc rk
                                           :fn-handle fn-handle
                                           :slot-arr slot-arr
                                           :arg-vals-seg arg-vals-seg
                                           :kernel-params-seg kernel-params-seg
                                           :cl-global-seg cl-global-seg
                                           :cl-local-seg cl-local-seg
                                           :launch-args launch-args
                                           :cpu-launch-args cpu-launch-args)))
                                rendered-kernels)]
     {:uop-executable? true
      :name name-str
      :backend :uop
      :uop-target uop-target
      :ctx ctx
      :invars in-spec
      :outvars out-spec
      :graph uop-graph
      :uop-graph uop-graph
      :schedule sched
      :module compiled-mod
      :handle (or compiled-mod true)
      :prepared-kernels prepared-kernels
      :num-slots num-slots
      :slot-ptrs slot-ptrs
      :intermediate-buffers intermediate-buffers
      :output-pool output-pool
      :exec-turn exec-turn
      :exec-arena exec-arena
      :warmed-up? (atom false)
      :lock (ReentrantLock.)})))

(defn destroy-uop-executable!
  "Frees pre-allocated intermediate stage buffers, ping-pong output buffers, and parameter pointer segments for `uop-exec`."
  [ctx uop-exec]
  (when (:uop-executable? uop-exec)
    (doseq [[_ buf] (:intermediate-buffers uop-exec)]
      (destroy-buffer! ctx buf))
    (doseq [pool (:output-pool uop-exec)]
      (doseq [[_ buf] pool]
        (destroy-buffer! ctx (assoc buf :owned? true))))
    (when-let [^Arena a (:exec-arena uop-exec)]
      (when (.isAlive (.scope a))
        (try (.close a) (catch Throwable _ nil)))))
  nil)

(defn execute-uop-executable
  "Executes a compiled `UOpExecutable` given positional `input-buffers` (ordered matching `invars`).
   Returns a map `{out-kw -> UOpBuffer}`."
  [ctx uop-exec input-buffers]
  (let [^ReentrantLock lock (:lock uop-exec)]
    (.lock lock)
    (try
      (let [uop-target (:uop-target uop-exec)
            sched (:schedule uop-exec)
            buffers-meta (:buffers sched)
            output-slots (:output-slots sched)
            inter-bufs (:intermediate-buffers uop-exec)
            ;; 1. Acquire pre-allocated ping-pong output buffer set (or allocate fresh if pool absent)
            pool (:output-pool uop-exec)
            out-bufs (if (and (seq pool) (pos? (count output-slots)))
                       (let [idx (mod (swap! (:exec-turn uop-exec) inc) (count pool))]
                         (nth pool idx))
                       (into {}
                             (map (fn [[_out-kw slot]]
                                    (let [b-info (get buffers-meta slot)]
                                      [slot (allocate-device-buffer ctx (:shape b-info) (:dtype b-info))]))
                                  output-slots)))
            ;; 2. Build slot -> MemorySegment pointer lookup table
            ^"[Ljava.lang.foreign.MemorySegment;" slot-ptrs (:slot-ptrs uop-exec)]
        (java.util.Arrays/fill slot-ptrs nil)
        (dotimes [slot (count input-buffers)]
          (let [u-buf (nth input-buffers slot)
                dev-b (if (uop-buffer? u-buf)
                        u-buf
                        (let [b-info (get buffers-meta slot)]
                          (host->device ctx u-buf (:shape b-info) (:dtype b-info))))]
            (aset slot-ptrs (int slot) ^MemorySegment (:ptr dev-b))))
        (doseq [[slot b] inter-bufs]
          (aset slot-ptrs (int slot) ^MemorySegment (:ptr b)))
        (doseq [[slot b] out-bufs]
          (aset slot-ptrs (int slot) ^MemorySegment (:ptr b)))

        ;; 3. Dispatch all scheduled kernels sequentially
        (case uop-target
          :rocm
          (let [hip (or (:hip ctx) (init-hip-bindings!))
                ^MethodHandle launch-mh (:hipModuleLaunchKernel hip)
                ^MethodHandle sync-mh (:hipDeviceSynchronize hip)
                sync-every? (boolean (System/getenv "UOP_SYNC_EVERY_KERNEL"))
                empty-obj-arr EMPTY-OBJECT-ARRAY
                pks (:prepared-kernels uop-exec)
                n-pks (count pks)]
            (dotimes [k-idx n-pks]
              (let [pk (nth pks k-idx)
                    ^ints slot-arr (:slot-arr pk)
                    n-slots (alength slot-arr)
                    ^MemorySegment arg-vals-seg (:arg-vals-seg pk)]
                (dotimes [i n-slots]
                  (let [slot (aget slot-arr i)
                        ^MemorySegment ptr (aget slot-ptrs slot)]
                    (when (nil? ptr)
                      (throw (ex-info (format "UOp kernel %d (%s) arg %d (slot %d) has NIL pointer in slot-ptrs!"
                                              (int k-idx) (str (:canonical-fn-name pk)) (int i) (int slot))
                                      {:kernel-idx k-idx :canonical-fn-name (:canonical-fn-name pk) :slot slot})))
                    (.setAtIndex arg-vals-seg ValueLayout/ADDRESS (long i) ptr)))
                (let [rc (int (.invokeWithArguments launch-mh ^"[Ljava.lang.Object;" (:launch-args pk)))]
                  (when-not (zero? rc)
                    (let [[gx gy gz] (:global-size pk)
                          [lx ly lz] (:local-size pk)]
                      (check-hip! rc (format "hipModuleLaunchKernel for kernel %d (%s) grid=[%d %d %d] block=[%d %d %d]"
                                             k-idx (:canonical-fn-name pk) (int gx) (int gy) (int gz) (int lx) (int ly) (int lz))))))
                (when sync-every?
                  (let [rc-sync (int (.invokeWithArguments sync-mh empty-obj-arr))]
                    (when-not (zero? rc-sync)
                      (check-hip! rc-sync (format "hipDeviceSynchronize after kernel %d (%s)" k-idx (:canonical-fn-name pk))))))))
            (when-not sync-every?
              (let [rc-sync (int (.invokeWithArguments sync-mh empty-obj-arr))]
                (when-not (zero? rc-sync)
                  (check-hip! rc-sync "hipDeviceSynchronize after enqueuing uop kernel graph")))))

          :nv
          (let [nv (or (:nv ctx) (init-nv-bindings!))
                ^MethodHandle set-ctx (:cuCtxSetCurrent nv)
                ^MethodHandle launch-mh (:cuLaunchKernel nv)
                ^MethodHandle sync-mh (:cuCtxSynchronize nv)
                sync-every? (boolean (System/getenv "UOP_SYNC_EVERY_KERNEL"))
                empty-obj-arr EMPTY-OBJECT-ARRAY
                pks (:prepared-kernels uop-exec)
                n-pks (count pks)]
            (check-cu! (int (.invokeWithArguments set-ctx (into-array Object [(:cu-ctx nv)]))) "cuCtxSetCurrent")
            (dotimes [k-idx n-pks]
              (let [pk (nth pks k-idx)
                    ^ints slot-arr (:slot-arr pk)
                    n-slots (alength slot-arr)
                    ^MemorySegment arg-vals-seg (:arg-vals-seg pk)]
                (dotimes [i n-slots]
                  (let [slot (aget slot-arr i)
                        ^MemorySegment ptr (aget slot-ptrs slot)]
                    (when (nil? ptr)
                      (throw (ex-info (format "UOp NV kernel %d (%s) arg %d (slot %d) has NIL pointer in slot-ptrs!"
                                              (int k-idx) (str (:canonical-fn-name pk)) (int i) (int slot))
                                      {:kernel-idx k-idx :canonical-fn-name (:canonical-fn-name pk) :slot slot})))
                    (.setAtIndex arg-vals-seg ValueLayout/ADDRESS (long i) ptr)))
                (let [rc (int (.invokeWithArguments launch-mh ^"[Ljava.lang.Object;" (:launch-args pk)))]
                  (when-not (zero? rc)
                    (let [[gx gy gz] (:global-size pk)
                          [lx ly lz] (:local-size pk)]
                      (check-cu! rc (format "cuLaunchKernel for kernel %d (%s) grid=[%d %d %d] block=[%d %d %d]"
                                            k-idx (:canonical-fn-name pk) (int gx) (int gy) (int gz) (int lx) (int ly) (int lz))))))
                (when sync-every?
                  (let [rc-sync (int (.invokeWithArguments sync-mh empty-obj-arr))]
                    (when-not (zero? rc-sync)
                      (check-cu! rc-sync (format "cuCtxSynchronize after kernel %d (%s)" k-idx (:canonical-fn-name pk))))))))
            (when-not sync-every?
              (let [rc-sync (int (.invokeWithArguments sync-mh empty-obj-arr))]
                (when-not (zero? rc-sync)
                  (check-cu! rc-sync "cuCtxSynchronize after enqueuing uop NV kernel graph")))))

          :intel
          (let [cl (or (:opencl ctx) (init-opencl-bindings!))
                ^MethodHandle set-arg-mh (:clSetKernelArg cl)
                ^MethodHandle enqueue-mh (:clEnqueueNDRangeKernel cl)
                ^MethodHandle finish-mh (:clFinish cl)
                cl-queue (:queue-handle cl)
                sync-every? (boolean (System/getenv "UOP_SYNC_EVERY_KERNEL"))
                pks (:prepared-kernels uop-exec)
                n-pks (count pks)]
            (dotimes [k-idx n-pks]
              (let [pk (nth pks k-idx)
                    ^ints slot-arr (:slot-arr pk)
                    n-slots (alength slot-arr)
                    ^MemorySegment arg-vals-seg (:arg-vals-seg pk)
                    ^MemorySegment k-handle (:fn-handle pk)]
                (dotimes [i n-slots]
                  (let [slot (aget slot-arr i)
                        ^MemorySegment ptr (aget slot-ptrs slot)]
                    (when (nil? ptr)
                      (throw (ex-info (format "UOp Intel kernel %d (%s) arg %d (slot %d) has NIL pointer in slot-ptrs!"
                                              (int k-idx) (str (:canonical-fn-name pk)) (int i) (int slot))
                                      {:kernel-idx k-idx :canonical-fn-name (:canonical-fn-name pk) :slot slot})))
                    (.setAtIndex arg-vals-seg ValueLayout/ADDRESS (long i) ptr)
                    (let [arg-slice (.asSlice arg-vals-seg (* i 8) 8)
                          rc-arg (int (.invokeWithArguments set-arg-mh
                                                            (into-array Object [k-handle (int i) (long 8) arg-slice])))]
                      (when-not (zero? rc-arg)
                        (check-cl! rc-arg (format "clSetKernelArg for kernel %d (%s) arg %d"
                                                  k-idx (:canonical-fn-name pk) i))))))
                (let [rc (int (.invokeWithArguments enqueue-mh ^"[Ljava.lang.Object;" (:launch-args pk)))]
                  (when-not (zero? rc)
                    (let [[gx gy gz] (:global-size pk)
                          [lx ly lz] (:local-size pk)]
                      (check-cl! rc (format "clEnqueueNDRangeKernel for kernel %d (%s) grid=[%d %d %d] block=[%d %d %d]"
                                            k-idx (:canonical-fn-name pk) (int gx) (int gy) (int gz) (int lx) (int ly) (int lz))))))
                (when sync-every?
                  (let [rc-sync (int (.invokeWithArguments finish-mh (into-array Object [cl-queue])))]
                    (when-not (zero? rc-sync)
                      (check-cl! rc-sync (format "clFinish after kernel %d (%s)" k-idx (:canonical-fn-name pk))))))))
            (when-not sync-every?
              (let [rc-sync (int (.invokeWithArguments finish-mh (into-array Object [cl-queue])))]
                (when-not (zero? rc-sync)
                  (check-cl! rc-sync "clFinish after enqueuing uop Intel OpenCL kernel graph")))))

          ;; CPU execution
          (let [pks (:prepared-kernels uop-exec)
                n-pks (count pks)]
            (dotimes [k-idx n-pks]
              (let [pk (nth pks k-idx)
                    ^ints slot-arr (:slot-arr pk)
                    n-slots (alength slot-arr)
                    ^MemorySegment arg-vals-seg (:arg-vals-seg pk)
                    ^MethodHandle fn-handle (:fn-handle pk)]
                (dotimes [i n-slots]
                  (let [slot (aget slot-arr i)
                        ^MemorySegment ptr (aget slot-ptrs slot)]
                    (when (nil? ptr)
                      (throw (ex-info (format "UOp kernel %d (%s) arg %d (slot %d) has NIL pointer in slot-ptrs!"
                                              (int k-idx) (str (:canonical-fn-name pk)) (int i) (int slot))
                                      {:kernel-idx k-idx :canonical-fn-name (:canonical-fn-name pk) :slot slot})))
                    (.setAtIndex arg-vals-seg ValueLayout/ADDRESS (long i) ptr)))
                (.invokeWithArguments fn-handle ^"[Ljava.lang.Object;" (:cpu-launch-args pk))))))

        ;; 4. Return `{out-kw -> UOpBuffer}` map
        (into {}
              (map (fn [[out-kw slot]]
                     [out-kw (get out-bufs slot)])
                   output-slots)))
      (finally
        (.unlock lock)))))

;; -----------------------------------------------------------------------------
;; 6. Compatibility & Delegation Helpers
;; -----------------------------------------------------------------------------

(defn buffer-from-host-buffer
  "Compatibility helper for allocating and transferring a host buffer to device memory."
  ([ctx data shape dtype-or-code]
   (let [dt (cond
              (keyword? dtype-or-code) dtype-or-code
              (= (int dtype-or-code) 4) :i32
              (= (int dtype-or-code) 13) :bf16
              (= (int dtype-or-code) 2) :i8
              (= (int dtype-or-code) 10) :f32
              :else :f32)]
     (host->device ctx data shape dt)))
  ([ctx _client data shape dtype-or-code]
   (buffer-from-host-buffer ctx data shape dtype-or-code)))

(defn buffer-to-host-buffer
  "Compatibility helper for transferring device memory back to host floats."
  ([ctx buf] (device->host-floats ctx buf))
  ([ctx buf n-elements] (device->host-floats ctx buf (long n-elements)))
  ([ctx buf n-elements _dtype] (device->host-floats ctx buf (long n-elements))))

(defn execute-executable
  "Compatibility helper for executing compiled executables."
  ([ctx exec inputs]
   (execute-executable ctx exec inputs nil))
  ([ctx exec inputs n-outputs]
   (let [handle (or (:handle exec) exec)
         uop-exec (if (:uop-executable? handle) handle exec)]
     (if (:uop-executable? uop-exec)
       (let [out-map (execute-uop-executable ctx uop-exec inputs)
             outvars (or (get-in uop-exec [:uop-graph :outvars]) (get-in uop-exec [:graph :outvars]))
             ordered (if (seq outvars)
                       (mapv #(get out-map %) outvars)
                       (vec (vals out-map)))]
         (if (and n-outputs (= 1 (int n-outputs)))
           (first ordered)
           ordered))
       (if (fn? uop-exec)
         (uop-exec inputs)
         (throw (ex-info "Unknown executable type for execute-executable" {:exec exec})))))))

