#ifndef _COMMON_H_
#define _COMMON_H_

#include <ctime>

#ifdef HUNTKTM_LIBSTATUS_BACKEND_METAX_STUB

#include <cstdio>

using nvmlReturn_t = int;
using dcgmReturn_t = int;
using nvmlDevice_t = int;
using nvmlPstates_t = int;
using dcgmHandle_t = int;
using dcgmGpuGrp_t = int;
using dcgmFieldGrp_t = int;
using nvmlGpmMetricsGet_t = int;
using nvmlGpmSample_t = int;

static constexpr int NVML_SUCCESS = 0;
static constexpr int DCGM_ST_OK = 0;

inline const char *nvmlErrorString(nvmlReturn_t) { return "metax-stub"; }
inline const char *errorString(dcgmReturn_t) { return "metax-stub"; }

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlMemory_v2_st {
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
    unsigned int version;
} nvmlMemory_v2_t;

#else

#include <nvml.h>

#endif

#ifndef NVML_RT_CALL
#define NVML_RT_CALL( call )                                                                                           \
    {                                                                                                                  \
        auto status = static_cast<nvmlReturn_t>( call );                                                               \
        if ( status != NVML_SUCCESS )                                                                                  \
            fprintf( stderr,                                                                                           \
                     "ERROR: CUDA NVML call \"%s\" in line %d of file %s failed "                                      \
                     "with "                                                                                           \
                     "%s (%d).\n",                                                                                     \
                     #call,                                                                                            \
                     __LINE__,                                                                                         \
                     __FILE__,                                                                                         \
                     nvmlErrorString( status ),                                                                        \
                     status );                                                                                         \
    }
#endif  // NVML_RT_CALL

#ifndef DCGM_RT_CALL
#define DCGM_RT_CALL( call )                                                                                           \
    {                                                                                                                  \
        auto status = static_cast<dcgmReturn_t>( call );                                                               \
        if ( status != DCGM_ST_OK )                                                                                    \
        {                                                                                                              \
            fprintf( stderr,                                                                                           \
                     "ERROR: DCGM call \"%s\" in line %d of file %s failed "                                           \
                     "with "                                                                                           \
                     "%s (%d).\n",                                                                                     \
                     #call,                                                                                            \
                     __LINE__,                                                                                         \
                     __FILE__,                                                                                         \
                     errorString( status ),                                                                           \
                     status );                                                                                         \
        }                                                                                                              \
    }
#endif  // DCGM_RT_CALL

typedef struct _stats {
    std::time_t        timestamp;
    // uint               temperature;
    // uint               powerUsage;
    // uint               powerLimit;
    nvmlUtilization_t  utilization;
    nvmlMemory_t       memory;
    // unsigned long long throttleReasons;
    // uint               clockSM;
    // uint               clockGraphics;
    // uint               clockMemory;
    // uint               clockMemoryMax;
    nvmlPstates_t      performanceState;
} stats_t;

#endif // _COMMON_H_
