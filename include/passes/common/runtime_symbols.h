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

inline bool isKernelLaunchPopConfigSymbol(const std::string &name) {
    return name.find("__hcPopCallConfiguration") != std::string::npos;
}

inline bool isKernelLaunchPushConfigSymbol(const std::string &name) {
    return name.find("__hcPushCallConfiguration") != std::string::npos;
}

inline bool isKernelLaunchConfigSymbol(const std::string &name) {
    return isKernelLaunchPopConfigSymbol(name) || isKernelLaunchPushConfigSymbol(name);
}

inline bool isCudaMallocLike(const std::string &name) { return name == "hcMalloc"; }
inline bool isCudaMallocAsyncLike(const std::string &name) { return name == "hcMallocAsync"; }
inline bool isCudaMemcpyLike(const std::string &name) { return name == "hcMemcpy"; }
inline bool isCudaMemcpyAsyncLike(const std::string &name) { return name == "hcMemcpyAsync"; }
inline bool isCudaMemsetLike(const std::string &name) { return name == "hcMemset"; }
inline bool isCudaFreeLike(const std::string &name) { return name == "hcFree"; }
inline bool isCudaFreeAsyncLike(const std::string &name) { return name == "hcFreeAsync"; }
inline bool isCudaStreamCreateLike(const std::string &name) { return name == "hcStreamCreate"; }
inline bool isCudaEventCreateLike(const std::string &name) { return name == "hcEventCreate"; }
inline bool isCudaEventRecordLike(const std::string &name) { return name == "hcEventRecord"; }
inline bool isCudaStreamWaitEventLike(const std::string &name) { return name == "hcStreamWaitEvent"; }
inline bool isCudaDeviceSynchronizeLike(const std::string &name) { return name == "hcDeviceSynchronize"; }
inline bool isCudaSetDeviceLike(const std::string &name) { return name == "hcSetDevice"; }
inline bool isCudaLaunchKernelLike(const std::string &name) { return name == "hcLaunchKernel"; }
inline bool isCudaMemPrefetchAsyncLike(const std::string &name) { return name == "hcMemPrefetchAsync"; }
inline bool isAnyCudaLike(const std::string &name) { return name.rfind("hc", 0) == 0; }

}  // namespace huntktm

#endif
