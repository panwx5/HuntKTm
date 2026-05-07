#include "runtime/wrapper/wrapper.h"
#include "runtime/common/common.h"
#include "runtime/wrapper/runtime_interface.h"
#include <bits/stdint-uintn.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>

Runtime *R = nullptr;

namespace {
constexpr bool kDisableAsyncMempool = HUNTKTM_DISABLE_ASYNC_MEMPOOL != 0;
}

extern "C" {

hcError_t hcMallocWrapper(void **dev_ptr, size_t size) {
    if (R->is_lazy()) {
        // @TODO: handle memory excess
        void *fake_addr = R->allocate_fake_addr(size);
        R->register_fake_addr(fake_addr, size);
        *dev_ptr = fake_addr;
        R->register_hc_operation(new hcMallocOperands(fake_addr, size));
        WRAPPER_LOG("[Lazy] hcMallocWrapper: %p, %zu, fake_addr: %p", fake_addr, size, *dev_ptr);
        return cudaSuccess;
    }

    cudaError_t err = hcMalloc(dev_ptr, size);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcMallocWrapper: %p, %zu, %s", *dev_ptr, size, error_string);
    return err;
}

hcError_t hcMallocAsyncWrapper(void **dev_ptr, size_t size, cudaStream_t original_stream) {
    if (kDisableAsyncMempool) {
        (void)original_stream;
        return hcMallocWrapper(dev_ptr, size);
    }
    if (R->is_lazy()) {
        return hcMallocWrapper(dev_ptr, size);
    }

    cudaStream_t stream = R->get_stream(original_stream);
    cudaError_t err = hcMallocAsync(dev_ptr, size, stream);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcMallocAsyncWrapper: %p, %zu, %p -> %p, %s", *dev_ptr, size, original_stream, stream, error_string);
    return err;
}

hcError_t hcStreamCreateWrapper(cudaStream_t *stream_ptr) {
    *stream_ptr = R->allocate_runtime_stream();
    WRAPPER_LOG("hcStreamCreateWrapper: mapped stream slot %p", *stream_ptr);
    return cudaSuccess;
}

hcError_t hcMemsetWrapper(void *dst, int value, size_t count) {
    if (R->is_lazy() && R->is_fake_addr(dst)) {
        R->register_hc_operation(new hcMemsetOperands(dst, value, count));
        WRAPPER_LOG("[Lazy] hcMemsetWrapper: %p, %d, %zu", dst, value, count);
        return cudaSuccess;
    }

    cudaError_t err = hcMemset(dst, value, count);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcMemsetWrapper: %p, %d, %zu, %s", dst, value, count, error_string);
    return err;
}

hcError_t hcMemcpyWrapper(void *dst, void *src, size_t count, cudaMemcpyKind kind) {
    if (R->is_lazy()) {
        // if GPU memory has already been allocated, eagerly execute
        // @BUG: if 'dst' is registered to lazily execute before, the execution order can not be guaranteed
        if ((kind == cudaMemcpyHostToDevice && !R->is_fake_addr(dst)) || 
            (kind == cudaMemcpyDeviceToHost && !R->is_fake_addr(src)) ||
            (kind == cudaMemcpyDeviceToDevice && (!R->is_fake_addr(dst) && !R->is_fake_addr(src)))) {
            cudaError_t err = hcMemcpy(dst, src, count, (hcMemcpyKind)kind);
            const char *error_string = hcGetErrorString(err);
            WRAPPER_LOG("hcMemcpyWrapper: %p, %p, %zu, %d, %s", dst, src, count, kind, error_string);
            return err;
        }
        R->register_hc_operation(new hcMemcpyOperands(dst, src, count, kind));
        WRAPPER_LOG("[Lazy] hcMemcpyWrapper: %p, %p, %zu, %d", dst, src, count, kind);
        return cudaSuccess;
    }

    cudaError_t err = hcMemcpy(dst, src, count, (hcMemcpyKind)kind);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcMemcpyWrapper: %p, %p, %zu, %d, %s", dst, src, count, kind, error_string);
    return err;
}

hcError_t hcMemcpyAsyncWrapper(void *dst, void *src, size_t count, cudaMemcpyKind kind, cudaStream_t original_stream) {
    if (R->is_lazy()) {
        R->register_hc_operation(new hcMemcpyOperands(dst, src, count, kind));
        WRAPPER_LOG("[Lazy] hcMemcpyAsyncWrapper: %p, %p, %zu, %d, %p", dst, src, count, kind, original_stream);
        return cudaSuccess;
    }
    cudaStream_t stream = R->get_stream(original_stream);
    cudaError_t err = hcMemcpyAsync(dst, src, count, (hcMemcpyKind)kind, stream);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcMemcpyAsyncWrapper: %p, %p, %zu, %d, %p -> %p, %s", dst, src, count, kind, original_stream, stream, error_string);
    return err;
}

hcError_t hcFreeWrapper(void *dev_ptr) {
    if (R->is_lazy() || (R->was_lazy() && R->is_fake_addr(dev_ptr))) {
        R->register_hc_operation(new hcFreeOperands(dev_ptr));
        WRAPPER_LOG("[Lazy] hcFreeWrapper: %p", dev_ptr);
        return cudaSuccess;
    }

    cudaError_t err = hcFree(dev_ptr);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcFreeWrapper: %p, %s", dev_ptr, error_string);
    return err;
}

hcError_t hcFreeAsyncWrapper(void *dev_ptr, cudaStream_t original_stream) {
    if (kDisableAsyncMempool) {
        (void)original_stream;
        return hcFreeWrapper(dev_ptr);
    }
    if (R->is_lazy() || (R->was_lazy() && R->is_fake_addr(dev_ptr))) {
        return hcFreeWrapper(dev_ptr);
    }

    cudaStream_t stream = R->get_stream(original_stream);
    cudaError_t err = hcFreeAsync(dev_ptr, stream);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcFreeAsyncWrapper: %p, %p -> %p, %s", dev_ptr, original_stream, stream, error_string);
    return err;
}

// Predict the peak memory usage based on the memory graph
int64_t hcPredictPeakMemory(int64_t **memory_graph, int64_t *num_node_per_stream, int64_t num_stream) {
    int64_t peak_memory = 0;
    for (uint32_t i = 0; i < num_stream; i++) {
        int64_t accumulated_stream_memory = 0;
        int64_t max_stream_memory = 0;
        for (uint32_t j = 0; j < num_node_per_stream[i]; j++) {
            accumulated_stream_memory += memory_graph[i][j];
            max_stream_memory = std::max(max_stream_memory, accumulated_stream_memory);
        }
        peak_memory += max_stream_memory;
    }
    WRAPPER_LOG("Predicted peak memory usage: %lu bytes", peak_memory);
    return peak_memory;
}

// Schedule the whole task to a specific device based on number of threads and memory usage
hcError_t hcTaskSchedule(uint32_t num_threads, uint32_t num_reg, uint32_t num_shmem, uint64_t total_mem, uint32_t num_stream, bool use_memory_pool) {
    // ignore grid_dim and block_dim currently
    if (num_stream <= 0) {
        num_stream = 1;
    }
    auto begin_time = std::chrono::high_resolution_clock::now();
    auto begin_during = std::chrono::duration_cast<std::chrono::milliseconds>(begin_time - R->start_time);
    fprintf(stderr, "Time when task scheduling starts: %ld ms\n", begin_during.count());
    WRAPPER_LOG("hcTaskSchedule: (%u, %u, %u, %zu, %u)", num_threads, num_reg, num_shmem, total_mem, num_stream);
    Task new_task(num_threads, num_reg, num_shmem, total_mem, TASK_READY, num_stream);
    WRAPPER_LOG("begin task scheduling");
    R->schedule_task(new_task);
    R->set_req(num_threads, num_reg, num_shmem, total_mem, num_stream);
    R->update_unreleased_memory(total_mem);
    WRAPPER_LOG("Task %d is scheduled to device %d", new_task.task_id, R->device_id);

    // Allocate memory pool
    if (kDisableAsyncMempool) {
        use_memory_pool = false;
    }
    R->set_use_memory_pool(use_memory_pool);
    if (use_memory_pool) {
        cudaMemPool_t memPool;
        cudaMemPoolProps poolProps = {};
        uint64_t poolSize = total_mem;
        poolProps.allocType = cudaMemAllocationTypePinned;
        poolProps.location.id = R->device_id;
        poolProps.location.type = cudaMemLocationTypeDevice;

        // CUDA_SAFE_CALL(cudaMemPoolCreate(&memPool, &poolProps));
        CUDA_SAFE_CALL(hcDeviceGetDefaultMemPool(&memPool, R->device_id));
        CUDA_SAFE_CALL(hcMemPoolSetAttribute(memPool, hcMemPoolAttrReleaseThreshold, &poolSize));

        // Warmup memory pool
        // cudaStream_t stream;
        // cudaStreamCreate(&stream);
        // void *ptr;
        // cudaMallocAsync(&ptr, poolSize, stream);
        // cudaFreeAsync(ptr, stream);
        // cudaStreamSynchronize(stream);

        WRAPPER_LOG("Allocated memory pool with size %lu", poolSize);
    }
    else {
        WRAPPER_LOG("Memory pool is not used");
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    auto end_during = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time);
    fprintf(stderr, "Time when task scheduling ends: %ld ms\n", end_during.count());

    return cudaSuccess;
}

// Schedule the whole task to a specific device based on number of threads and memory usage
hcError_t hcTaskScheduleLazy() {
    uint32_t num_threads = 0, num_reg = 0, num_shmem = 0;
    int64_t delta_mem = R->get_delta_allocated_memory();
    uint32_t num_stream = std::max(1, R->get_req().num_stream);
    WRAPPER_LOG("delta_mem is %ld in hcTaskScheduleLazy", delta_mem);
    // ignore grid_dim and block_dim currently
    WRAPPER_LOG("hcTaskScheduleLazy running");
    Task new_task(num_threads, num_reg, num_shmem, delta_mem, TASK_READY, num_stream);
    R->schedule_task(new_task);
    R->set_req(num_threads, num_reg, num_shmem, delta_mem, num_stream);
    R->update_unreleased_memory(delta_mem);
    WRAPPER_LOG("Task %d is scheduled to device %d", new_task.task_id, new_task.result.device_id);

    WRAPPER_LOG("[Lazy] hcTaskScheduleLazy: lazy mode");
    R->execute_lazy_operations();
    R->set_lazy(false);
    return cudaSuccess;
}

// Map original_stream to a new stream
hcError_t hcLaunchKernelWrapper(void *func, dim3 grid_dim, dim3 block_dim, void **args, size_t shared_mem=0, cudaStream_t original_stream=0) {
    cudaStream_t stream = R->get_stream(original_stream);
    WRAPPER_LOG("ready to launch kernel");
    cudaError_t err = hcLaunchKernel(func, grid_dim, block_dim, args, shared_mem, stream);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcLaunchKernelWrapper: %p, (%d, %d, %d), (%d, %d, %d), %p, %zu, %p, %s", \
        func, grid_dim.x, grid_dim.y, grid_dim.z, \
        block_dim.x, block_dim.y, block_dim.z, args, shared_mem, stream, error_string);
    return err;
}

// Ensure that the task is scheduled before launching a kernel.
void hcLaunchKernelPrepare(dim3 grid_dim, dim3 block_dim, size_t shared_mem = 0, cudaStream_t original_stream = 0) {
    (void)shared_mem;
    (void)original_stream;
    int gx = static_cast<int>(grid_dim.x);
    int gy = static_cast<int>(grid_dim.y);
    int gz = static_cast<int>(grid_dim.z);
    int bx = static_cast<int>(block_dim.x);
    int by = static_cast<int>(block_dim.y);
    int bz = static_cast<int>(block_dim.z);
    WRAPPER_LOG("hcLaunchKernelPrepare: %s", R->is_lazy() ? "lazy" : "eager");
    WRAPPER_LOG("grid_dim: (%d, %d, %d), block_dim: (%d, %d, %d)", gx, gy, gz, bx, by, bz);
    
    // If hcTaskScheduleLazy is not instrumented statically, call it before each kernel launching
    if (R->is_lazy()) {
        hcTaskScheduleLazy();
        WRAPPER_LOG("[Lazy] lazily scheduling task in hcLaunchKernelWrapper");
        R->set_lazy(true);
    }
}

hcError_t hcEventCreateWrapper(cudaEvent_t *event_ptr) {
    *event_ptr = R->allocate_runtime_event();
    WRAPPER_LOG("hcEventCreateWrapper: mapped event slot %p", *event_ptr);
    return cudaSuccess;
}

hcError_t hcEventRecordWrapper(cudaEvent_t event, cudaStream_t stream) {
    cudaEvent_t runtime_event = R->get_event(event);
    cudaStream_t runtime_stream = R->get_stream(stream);
    cudaError_t err = hcEventRecord(runtime_event, runtime_stream);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcEventRecordWrapper: %p -> %p, %p -> %p, %s", event, runtime_event, stream, runtime_stream, error_string);
    return err;
}

hcError_t hcStreamWaitEventWrapper(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
    cudaStream_t runtime_stream = R->get_stream(stream);
    cudaEvent_t runtime_event = R->get_event(event);
    cudaError_t err = hcStreamWaitEvent(runtime_stream, runtime_event, flags);
    const char *error_string = hcGetErrorString(err);
    WRAPPER_LOG("hcStreamWaitEventWrapper: %p -> %p, %p -> %p, %d, %s", stream, runtime_stream, event, runtime_event, flags, error_string);
    return err;
}

// cudaError_t cudaAllocMemPoolWrapper(cudaStream_t stream, size_t size) {
//     if (R->is_lazy()) {
//         assert(false && "cudaStreamCreateWrapper is not implemented for lazy runtime yet.");
//     }

//     cudaMemPool_t memPool;
//     cudaMemPoolProps poolProps = {};
//     poolProps.allocType = cudaMemAllocationTypePinned;
//     poolProps.location.id = R->device_id;
//     poolProps.location.type = cudaMemLocationTypeDevice;

//     cudaMemPoolCreate(&memPool, &poolProps);
//     cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &size);
    
//     return cudaSuccess;
// }

// Lookup the real address of a fake address
void *fakeAddrLookup(void *addr) {
    void *real_addr = R->get_real_addr(addr);
    // WRAPPER_LOG("fakeAddrLookup: %p -> %p", addr, real_addr);
    return real_addr;
}

void hcSetTaskHint(uint32_t num_threads, uint32_t num_reg, uint32_t num_shmem, uint32_t num_stream, bool use_memory_pool) {
    if (R == nullptr) {
        return;
    }
    R->set_req(num_threads, num_reg, num_shmem, 0, std::max(1u, num_stream));
    R->set_use_memory_pool(use_memory_pool && !kDisableAsyncMempool);
    WRAPPER_LOG("hcSetTaskHint: (%u, %u, %u, %u, %d)", num_threads, num_reg, num_shmem, num_stream, use_memory_pool);
}

// Initialize runtime status
void hcInitialize(bool is_lazy_runtime) {
    R = new Runtime();
    R->set_lazy(is_lazy_runtime);
    WRAPPER_LOG("hcInitialize: using %s runtime", is_lazy_runtime ? "lazy" : "eager");
}

// Release task resource
void hcFinalize() {
    WRAPPER_LOG("hcFinalize begin");
    if (R->is_lazy()) {
        R->execute_lazy_operations();
        if (R->cummulate_memory_usage() != 0) {
            R->dump_fake_addr_map();
        }
        assert(R->cummulate_memory_usage() == 0 && "Some memory has not been released when finalizing.");
    }
    cudaError_t error_string = hcGetLastError();
    WRAPPER_LOG("hcFinalize last error: %s", hcGetErrorString(error_string));
    Task finish_task(TASK_FINISHED);
    finish_task.req = R->get_req();
    finish_task.req.memory_alloc = R->get_unreleased_memory();
    R->schedule_task(finish_task);
    delete R;
    WRAPPER_LOG("hcFinalize end");
}

} // extern "C"
