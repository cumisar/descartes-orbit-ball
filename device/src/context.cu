#include "context.hpp"

#include <array>
#include <cstdint>
#include <cstring>

namespace descartes_device::runtime
{
    load_monitor::load_monitor(int ordinal)
    {
        std::array<char, 32> bus{};
        if (nvmlInit_v2() != NVML_SUCCESS)
            return;
        ready_ = cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), ordinal) == cudaSuccess
            && nvmlDeviceGetHandleByPciBusId_v2(bus.data(), &device_) == NVML_SUCCESS;
        if (!ready_)
            nvmlShutdown();
    }

    load_monitor::~load_monitor()
    {
        if (ready_)
            nvmlShutdown();
    }

    descartes_device_load load_monitor::measure() const
    {
        if (!ready_)
            throw std::runtime_error{"NVML is not available"};
        nvmlUtilization_t utilization{};
        nvmlMemory_t memory{};
        if (nvmlDeviceGetUtilizationRates(device_, &utilization) != NVML_SUCCESS
            || nvmlDeviceGetMemoryInfo(device_, &memory) != NVML_SUCCESS)
            throw std::runtime_error{"NVML cannot read the device"};
        return {static_cast<double>(utilization.gpu), static_cast<double>(memory.used) / (1024.0 * 1024.0)};
    }

    // Layers are large, so the pools keep oversized blocks for the next build of a run.
    static thrust::mr::pool_options caching_options()
    {
        thrust::mr::pool_options options = device_pool::get_default_options();
        options.cache_oversized = true;
        return options;
    }
}

using descartes_device::runtime::check;
using descartes_device::runtime::guarded;
using descartes_device::runtime::caching_options;
using descartes_device::runtime::pinned_pool;

descartes_context::descartes_context(int ordinal)
    : selected{ordinal}, device_blocks{&device_memory, &books, caching_options()},
      pinned_blocks{&pinned_memory, &books, caching_options()}, load{ordinal}
{
}

extern "C" descartes_status descartes_context_create(int ordinal, descartes_context** context)
{
    return guarded("descartes_context_create", [ordinal, context] { *context = new descartes_context{ordinal}; });
}

extern "C" void descartes_context_destroy(descartes_context* context)
{
    delete context;
}

extern "C" descartes_status descartes_describe(const descartes_context* context, descartes_device_information* information)
{
    return guarded("descartes_describe", [context, information] {
        cudaDeviceProp properties{};
        const int ordinal = context->selected.ordinal;
        check(cudaGetDeviceProperties(&properties, ordinal), "cudaGetDeviceProperties");
        *information = descartes_device_information{};
        std::strncpy(information->name, properties.name, sizeof information->name - 1);
        check(cudaDeviceGetPCIBusId(information->pci_bus, sizeof information->pci_bus, ordinal), "cudaDeviceGetPCIBusId");
        information->ordinal = ordinal;
        information->major = properties.major;
        information->minor = properties.minor;
        information->total_memory = properties.totalGlobalMem;
        check(cudaDriverGetVersion(&information->driver_version), "cudaDriverGetVersion");
        check(cudaRuntimeGetVersion(&information->runtime_version), "cudaRuntimeGetVersion");
    });
}

extern "C" descartes_status descartes_measure_load(const descartes_context* context, descartes_device_load* load)
{
    return guarded("descartes_measure_load", [context, load] { *load = context->load.measure(); });
}

extern "C" descartes_status descartes_pinned_allocate(descartes_context* context, std::uint64_t bytes, std::uint64_t alignment, void** memory)
{
    return guarded("descartes_pinned_allocate", [context, bytes, alignment, memory] {
        *memory = thrust::raw_pointer_cast(context->pinned_blocks.allocate(bytes, alignment));
    });
}

extern "C" void descartes_pinned_free(descartes_context* context, void* memory, std::uint64_t bytes, std::uint64_t alignment)
{
    // A C function may not throw; a failed release has no caller left to tell.
    (void)guarded("descartes_pinned_free", [context, memory, bytes, alignment] {
        context->pinned_blocks.deallocate(pinned_pool::pointer{memory}, bytes, alignment);
    });
}
