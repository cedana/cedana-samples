/**
  @file module_global_copies.cu
  @brief Copies and memsets into the middle of a driver-API module global, through its address.

  Loads a module from embedded PTX with cuModuleLoadData and looks up its __device__ array once,
  keeping the address, as host code that calls cudaMemcpyToSymbol or cudaGetSymbolAddress does.
  Every iteration writes into the middle of the array through that address: cuMemcpyHtoDAsync
  from the host, cuMemcpyDtoD and a one-copy cuMemcpyBatchAsync (the CUDA 12.8 entry point, from
  cuGetProcAddress as vLLM resolves it) from cudaMalloc buffers, and cuMemsetD32. A restore that
  puts the global at another address must send each of these to where the global now is, not to
  the old address or (for the batch) treat the old address as host memory; then the array, read
  back whole, has the wrong values or the copy fails.

  With no argument the work is 50 iterations. With a gate-file path as argv[1] it prints READY
  after the first iteration and iterates until that file exists, letting a test checkpoint and
  restore it mid-work, then create the gate. Every iteration first checks that the array still
  holds what the previous one left, and again after its own writes, along with that a new
  cuModuleGetGlobal finds the array where it was. A difference prints MISMATCH. Prints PASS and
  exits 0; non-zero on failure.
 */

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <dlfcn.h>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>

static const unsigned N = 64;  // elements of the global array
static const char PTX[] =
    ".version 7.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .global .align 4 .u32 arr[64];\n";

// Where each kind of write goes in the array, and how many elements it writes
static const unsigned HTOD_AT = 16, DTOD_AT = 20, MEMSET_AT = 28, BATCH_AT = 36, SPAN = 4;

// The driver API, from libcuda.so.1 (cuda.h maps names such as cuMemcpyHtoD to their _v2 symbols)
#define XSTR(x) STR(x)
#define STR(x) #x
#define DRIVER_FNS(X)                                                                      \
  X(cuGetErrorString) X(cuModuleLoadData) X(cuModuleGetGlobal) X(cuModuleUnload)           \
  X(cuMemcpyHtoDAsync) X(cuMemcpyDtoD) X(cuMemsetD32) X(cuMemcpyDtoH) X(cuStreamCreate)    \
  X(cuStreamSynchronize) X(cuStreamDestroy)
#define DECLARE(fn) static decltype(&fn) d_##fn;
DRIVER_FNS(DECLARE)

// The CUDA 12.8 cuMemcpyBatchAsync and its attributes, declared here because cuda.h before 12.8
// has none of it (and 13.0 changed the function)
struct MemLocation {
  unsigned type;
  int id;
};
struct MemcpyAttributes {
  unsigned srcAccessOrder;
  MemLocation srcLocHint;
  MemLocation dstLocHint;
  unsigned flags;
};
static const unsigned SRC_ACCESS_ORDER_STREAM = 1;
typedef CUresult (*BatchMemcpyFn)(CUdeviceptr *dsts, CUdeviceptr *srcs, size_t *sizes, size_t count,
                                  MemcpyAttributes *attrs, size_t *attrsIdxs, size_t numAttrs,
                                  size_t *failIdx, CUstream stream);
typedef CUresult (*GetProcAddressFn)(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags,
                                     CUdriverProcAddressQueryResult *status);
static BatchMemcpyFn batch_memcpy = nullptr;

static int load_driver() {
  void *h = dlopen("libcuda.so.1", RTLD_NOW);
  if (!h) {
    printf("FAIL dlopen libcuda.so.1: %s\n", dlerror());
    return 1;
  }
#define LOAD(fn)                                                \
  if (!(d_##fn = (decltype(&fn))dlsym(h, XSTR(fn)))) {          \
    printf("FAIL dlsym %s\n", XSTR(fn));                        \
    return 1;                                                   \
  }
  DRIVER_FNS(LOAD)
  GetProcAddressFn getProcAddress = (GetProcAddressFn)dlsym(h, "cuGetProcAddress_v2");
  if (!getProcAddress) {
    printf("FAIL dlsym cuGetProcAddress_v2\n");
    return 1;
  }
  void *fn = nullptr;
  CUdriverProcAddressQueryResult status;
  if (getProcAddress("cuMemcpyBatchAsync", &fn, 12080, 0, &status) != CUDA_SUCCESS || !fn) {
    printf("NOTE cuMemcpyBatchAsync is unavailable (driver older than CUDA 12.8), not batching\n");
    return 0;
  }
  batch_memcpy = (BatchMemcpyFn)fn;
  return 0;
}

static int check(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    printf("FAIL %s: %d %s\n", what, (int)e, cudaGetErrorString(e));
    return 1;
  }
  return 0;
}

static int check(CUresult r, const char *what) {
  if (r != CUDA_SUCCESS) {
    const char *s = nullptr;
    if (!d_cuGetErrorString || d_cuGetErrorString(r, &s) != CUDA_SUCCESS || !s) s = "unknown";
    printf("FAIL %s: %d %s\n", what, (int)r, s);
    return 1;
  }
  return 0;
}

static unsigned expected[N];

static int verify(CUdeviceptr arr, const char *when) {
  unsigned got[N];
  if (check(d_cuMemcpyDtoH(got, arr, sizeof(got)), "cuMemcpyDtoH arr")) return 2;
  for (unsigned i = 0; i < N; i++) {
    if (got[i] != expected[i]) {
      printf("MISMATCH arr[%u] = %u, expected %u (%s)\n", i, got[i], expected[i], when);
      return 3;
    }
  }
  return 0;
}

// One iteration's writes into the middle of arr, each of SPAN elements, valued from k
static int write_middle(CUdeviceptr arr, CUstream stream, unsigned *dtod_src, unsigned *batch_src, unsigned k) {
  unsigned host[SPAN], dev[SPAN], batch[SPAN];
  for (unsigned i = 0; i < SPAN; i++) {
    host[i] = k * 1000 + i;
    dev[i] = k * 1000 + 100 + i;
    batch[i] = k * 1000 + 300 + i;
  }
  if (check(cudaMemcpy(dtod_src, dev, sizeof(dev), cudaMemcpyHostToDevice), "cudaMemcpy dtod_src") ||
      check(cudaMemcpy(batch_src, batch, sizeof(batch), cudaMemcpyHostToDevice), "cudaMemcpy batch_src"))
    return 2;

  if (check(d_cuMemcpyHtoDAsync(arr + HTOD_AT * 4, host, sizeof(host), stream), "cuMemcpyHtoDAsync"))
    return 2;
  if (check(d_cuStreamSynchronize(stream), "cuStreamSynchronize")) return 2;
  if (check(d_cuMemcpyDtoD(arr + DTOD_AT * 4, (CUdeviceptr)dtod_src, sizeof(dev)), "cuMemcpyDtoD")) return 2;
  if (check(d_cuMemsetD32(arr + MEMSET_AT * 4, k * 1000 + 200, SPAN), "cuMemsetD32")) return 2;
  for (unsigned i = 0; i < SPAN; i++) {
    expected[HTOD_AT + i] = host[i];
    expected[DTOD_AT + i] = dev[i];
    expected[MEMSET_AT + i] = k * 1000 + 200;
  }

  if (batch_memcpy) {
    CUdeviceptr dst = arr + BATCH_AT * 4, src = (CUdeviceptr)batch_src;
    size_t size = sizeof(batch), attrsIdx = 0, failIdx = SIZE_MAX;
    MemcpyAttributes attrs{SRC_ACCESS_ORDER_STREAM, {0, 0}, {0, 0}, 0};
    CUresult r = batch_memcpy(&dst, &src, &size, 1, &attrs, &attrsIdx, 1, &failIdx, stream);
    if (r != CUDA_SUCCESS) {
      printf("FAIL cuMemcpyBatchAsync: %d, failIdx %zu\n", (int)r, failIdx);
      return 2;
    }
    if (check(d_cuStreamSynchronize(stream), "cuStreamSynchronize batch")) return 2;
    for (unsigned i = 0; i < SPAN; i++) expected[BATCH_AT + i] = batch[i];
  }
  return 0;
}

int main(int argc, char **argv) {
  setbuf(stdout, NULL);
  const char *gate = (argc > 1) ? argv[1] : nullptr;

  if (check(cudaSetDevice(0), "cudaSetDevice")) return 1;
  if (check(cudaFree(0), "cudaFree(0)")) return 1;  // makes the primary context current
  if (load_driver()) return 1;

  CUmodule mod;
  CUdeviceptr arr = 0;  // where the global was when first looked up, kept as host code keeps it
  size_t bytes = 0;
  if (check(d_cuModuleLoadData(&mod, PTX), "cuModuleLoadData")) return 1;
  if (check(d_cuModuleGetGlobal(&arr, &bytes, mod, "arr"), "cuModuleGetGlobal")) return 1;
  if (bytes != sizeof(expected)) {
    printf("FAIL arr is %zu bytes, expected %zu\n", bytes, sizeof(expected));
    return 1;
  }
  CUstream stream;
  if (check(d_cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate")) return 1;
  unsigned *dtod_src, *batch_src;
  if (check(cudaMalloc(&dtod_src, SPAN * 4), "cudaMalloc dtod_src") ||
      check(cudaMalloc(&batch_src, SPAN * 4), "cudaMalloc batch_src"))
    return 1;
  for (unsigned i = 0; i < N; i++) expected[i] = 0xdead0000u + i;  // around the writes
  if (check(cudaMemcpy((void *)arr, expected, sizeof(expected), cudaMemcpyHostToDevice), "cudaMemcpy arr"))
    return 1;

  long iterations = 0;
  while (true) {
    if (int rc = verify(arr, "before the next iteration")) return rc;
    if (int rc = write_middle(arr, stream, dtod_src, batch_src, (unsigned)iterations + 1)) return rc;
    iterations++;
    if (int rc = verify(arr, "after the iteration")) return rc;
    CUdeviceptr again = 0;
    if (check(d_cuModuleGetGlobal(&again, &bytes, mod, "arr"), "cuModuleGetGlobal again")) return 2;
    if (again != arr) {
      printf("MISMATCH arr moved: 0x%llx -> 0x%llx\n", (unsigned long long)arr, (unsigned long long)again);
      return 3;
    }
    if (iterations == 1 && gate) printf("READY\n");
    if (gate ? access(gate, F_OK) == 0 : iterations >= 50) break;
    if (gate) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  printf("ok   %ld iterations%s\n", iterations, batch_memcpy ? "" : " (no batch)");
  // After a restore, when gated: one more round of writes through the address from before it
  if (int rc = write_middle(arr, stream, dtod_src, batch_src, (unsigned)iterations + 1)) return rc;
  if (int rc = verify(arr, "after the iterations")) return rc;

  if (check(cudaFree(dtod_src), "cudaFree") || check(cudaFree(batch_src), "cudaFree")) return 5;
  if (check(d_cuStreamDestroy(stream), "cuStreamDestroy")) return 5;
  if (check(d_cuModuleUnload(mod), "cuModuleUnload")) return 5;
  printf("PASS\n");
  return 0;
}
