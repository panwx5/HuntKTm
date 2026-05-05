#ifndef HUNTKTM_RUNTIME_SYMBOLS_H
#define HUNTKTM_RUNTIME_SYMBOLS_H

#include <string>

namespace huntktm {

inline bool isExactRuntimeName(const std::string &name, const char *cuda_name, const char *wcuda_name, const char *hc_name = nullptr) {
    if (name == cuda_name || name == wcuda_name) {
        return true;
    }
    return hc_name != nullptr && name == hc_name;
}

inline bool containsRuntimeName(const std::string &name, const char *cuda_name, const char *wcuda_name, const char *hc_name = nullptr) {
    if (name.find(cuda_name) != std::string::npos || name.find(wcuda_name) != std::string::npos) {
        return true;
    }
    return hc_name != nullptr && name.find(hc_name) != std::string::npos;
}

inline bool isKernelLaunchConfigSymbol(const std::string &name) {
    return name.find("__cudaPushCallConfiguration") != std::string::npos ||
           name.find("__wcudaPushCallConfiguration") != std::string::npos ||
           name.find("__hcPushCallConfiguration") != std::string::npos;
}

inline bool isCudaMallocLike(const std::string &name) { return isExactRuntimeName(name, "cudaMalloc", "wcudaMalloc", "hcMalloc"); }
inline bool isCudaMallocAsyncLike(const std::string &name) { return isExactRuntimeName(name, "cudaMallocAsync", "wcudaMallocAsync", "hcMallocAsync"); }
inline bool isCudaMemcpyLike(const std::string &name) { return isExactRuntimeName(name, "cudaMemcpy", "wcudaMemcpy", "hcMemcpy"); }
inline bool isCudaMemcpyAsyncLike(const std::string &name) { return isExactRuntimeName(name, "cudaMemcpyAsync", "wcudaMemcpyAsync", "hcMemcpyAsync"); }
inline bool isCudaMemsetLike(const std::string &name) { return isExactRuntimeName(name, "cudaMemset", "wcudaMemset", "hcMemset"); }
inline bool isCudaFreeLike(const std::string &name) { return isExactRuntimeName(name, "cudaFree", "wcudaFree", "hcFree"); }
inline bool isCudaFreeAsyncLike(const std::string &name) { return isExactRuntimeName(name, "cudaFreeAsync", "wcudaFreeAsync", "hcFreeAsync"); }
inline bool isCudaStreamCreateLike(const std::string &name) { return isExactRuntimeName(name, "cudaStreamCreate", "wcudaStreamCreate", "hcStreamCreate"); }
inline bool isCudaEventCreateLike(const std::string &name) { return isExactRuntimeName(name, "cudaEventCreate", "wcudaEventCreate", "hcEventCreate"); }
inline bool isCudaEventRecordLike(const std::string &name) { return isExactRuntimeName(name, "cudaEventRecord", "wcudaEventRecord", "hcEventRecord"); }
inline bool isCudaStreamWaitEventLike(const std::string &name) { return isExactRuntimeName(name, "cudaStreamWaitEvent", "wcudaStreamWaitEvent", "hcStreamWaitEvent"); }
inline bool isCudaDeviceSynchronizeLike(const std::string &name) { return isExactRuntimeName(name, "cudaDeviceSynchronize", "wcudaDeviceSynchronize", "hcDeviceSynchronize"); }
inline bool isCudaSetDeviceLike(const std::string &name) { return isExactRuntimeName(name, "cudaSetDevice", "wcudaSetDevice", "hcSetDevice"); }
inline bool isCudaLaunchKernelLike(const std::string &name) { return isExactRuntimeName(name, "cudaLaunchKernel", "wcudaLaunchKernel", "hcLaunchKernel"); }
inline bool isCudaMemPrefetchAsyncLike(const std::string &name) { return isExactRuntimeName(name, "cudaMemPrefetchAsync", "wcudaMemPrefetchAsync", "hcMemPrefetchAsync"); }
inline bool isAnyCudaLike(const std::string &name) { return containsRuntimeName(name, "cuda", "wcuda", "hc"); }

}  // namespace huntktm

#endif
