#ifndef DESCARTES_DEVICE_CONTEXT_HPP
#define DESCARTES_DEVICE_CONTEXT_HPP

#include "descartes_device/device.h"

#include <cuda_runtime.h>
#include <nvml.h>
#include <thrust/memory.h>
#include <thrust/mr/allocator.h>
#include <thrust/mr/disjoint_pool.h>
#include <thrust/mr/new.h>
#include <thrust/system/cuda/memory_resource.h>
#include <thrust/system_error.h>

#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>

namespace descartes_device::runtime
{
    inline void check(cudaError_t error, const char* what)
    {
        if (error != cudaSuccess)
            throw thrust::system_error{error, thrust::cuda_category(), what};
    }

    // The device of a thread; set once by the context, before anything else it owns.
    struct selected_device
    {
        int ordinal;

        explicit selected_device(int chosen) : ordinal{chosen} { check(cudaSetDevice(chosen), "cudaSetDevice"); }
    };

    class stream
    {
    private:
        cudaStream_t handle_ = nullptr;

    public:
        stream() { check(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking), "cudaStreamCreate"); }
        stream(const stream&) = delete;
        stream& operator=(const stream&) = delete;
        ~stream() { cudaStreamDestroy(handle_); }

        cudaStream_t handle() const noexcept { return handle_; }
        void synchronize() const { check(cudaStreamSynchronize(handle_), "cudaStreamSynchronize"); }
    };

    using bookkeeping = thrust::mr::new_delete_resource;
    template<typename Upstream>
    using pool = thrust::mr::disjoint_unsynchronized_pool_resource<Upstream, bookkeeping>;
    using device_pool = pool<thrust::system::cuda::memory_resource>;
    using pinned_pool = pool<thrust::system::cuda::universal_host_pinned_memory_resource>;

    // NVML for the device's load, when the driver provides it.
    class load_monitor
    {
    private:
        bool ready_ = false;
        nvmlDevice_t device_{};

    public:
        explicit load_monitor(int ordinal);
        load_monitor(const load_monitor&) = delete;
        load_monitor& operator=(const load_monitor&) = delete;
        ~load_monitor();

        descartes_device_load measure() const;
    };

    // Uninitialised storage from a borrowed pool, which must outlive this owner.
    // The deleter retains the allocator and count needed to release the same allocation.
    template<typename T, typename Resource>
    class pool_array
    {
        using Allocator = thrust::mr::allocator<T, Resource>;

        struct allocation_deleter
        {
            using pointer = typename Allocator::pointer;

            Allocator allocator;
            std::size_t count;

            void operator()(pointer data) noexcept { allocator.deallocate(data, count); }
        };

        using Storage = std::unique_ptr<T, allocation_deleter>;

        Storage storage_;

    public:
        pool_array(Resource& resource, std::size_t size) : storage_{allocate_(resource, size)}
        {
        }

        T* data() const noexcept { return thrust::raw_pointer_cast(storage_.get()); }
        std::size_t size() const noexcept { return storage_ ? storage_.get_deleter().count : 0; }

    private:
        static Storage allocate_(Resource& resource, std::size_t size)
        {
            if (size > std::numeric_limits<std::size_t>::max() / sizeof(T))
                throw std::length_error{"CUDA buffer size exceeds the addressable byte count"};
            Allocator allocator{&resource};
            return Storage{size == 0 ? nullptr : allocator.allocate(size), allocation_deleter{allocator, size}};
        }
    };

    template<typename T>
    using device_array = pool_array<T, device_pool>;

    // Runs one call of the interface: whatever it throws becomes the returned status.
    template<typename Action>
    descartes_status guarded(const char* what, Action&& action) noexcept
    {
        descartes_status status{};
        try
        {
            action();
            return status;
        }
        catch (const std::exception& error)
        {
            status.code = 1;
            std::snprintf(status.message, sizeof status.message, "%s: %s", what, error.what());
        }
        catch (...)
        {
            status.code = 1;
            std::snprintf(status.message, sizeof status.message, "%s: an unknown exception", what);
        }
        return status;
    }
}

struct descartes_context
{
    descartes_device::runtime::selected_device selected;
    thrust::system::cuda::memory_resource device_memory;
    thrust::system::cuda::universal_host_pinned_memory_resource pinned_memory;
    descartes_device::runtime::bookkeeping books;
    descartes_device::runtime::device_pool device_blocks;
    descartes_device::runtime::pinned_pool pinned_blocks;
    descartes_device::runtime::stream work;
    descartes_device::runtime::load_monitor load;

    explicit descartes_context(int ordinal);
};

#endif
