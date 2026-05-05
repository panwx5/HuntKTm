#ifndef WRAPPER_H
#define WRAPPER_H

#include <bits/stdint-uintn.h>
#include <cstdio>
#include <ctime>
#include <hcr/hc_runtime_api.h>

using cudaError_t = hcError_t;
using cudaStream_t = hcStream_t;
using cudaEvent_t = hcEvent_t;
using cudaMemPool_t = hcMemPool_t;
using cudaMemPoolProps = hcMemPoolProps;
using cudaMemcpyKind = hcMemcpyKind;
using cudaDeviceProp = hcDeviceProp_t;

static constexpr auto cudaSuccess = hcSuccess;
static constexpr auto cudaMemcpyHostToDevice = hcMemcpyHostToDevice;
static constexpr auto cudaMemcpyDeviceToHost = hcMemcpyDeviceToHost;
static constexpr auto cudaMemcpyDeviceToDevice = hcMemcpyDeviceToDevice;
static constexpr auto cudaMemAllocationTypePinned = hcMemAllocationTypePinned;
static constexpr auto cudaMemLocationTypeDevice = hcMemLocationTypeDevice;
static constexpr auto cudaMemPoolAttrReleaseThreshold = hcMemPoolAttrReleaseThreshold;

#ifdef WRAPPER_DEBUG
#define WRAPPER_LOG(format, ...)                                                \
    do {                                                                        \
    fprintf(stderr, "[Wrapper] " format "\n", ##__VA_ARGS__);                   \
    fflush(stderr);                                                             \
    } while (0)
#else
#define WRAPPER_LOG(format, ...) do {} while (0)
#endif

extern "C" {
void hcSetTaskHint(uint32_t num_threads, uint32_t num_reg, uint32_t num_shmem,
                   uint32_t num_stream, bool use_memory_pool);
}

#endif // WRAPPER_H
