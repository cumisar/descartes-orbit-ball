// Independent calibration probes for the CUDA rate model in A1.
#include "context.hpp"
#include "descartes_device/kernel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

using descartes_device::runtime::check;
using descartes_device::runtime::guarded;
using descartes_device::runtime::device_array;
using descartes_device::runtime::pool_array;
using descartes_device::runtime::pinned_pool;

namespace device = descartes_device;
using device::word;

namespace
{
    class timing_event
    {
    private:
        cudaEvent_t event_{};

    public:
        timing_event() { check(cudaEventCreate(&event_), "cudaEventCreate"); }
        timing_event(const timing_event&) = delete;
        timing_event& operator=(const timing_event&) = delete;
        ~timing_event() { cudaEventDestroy(event_); }
        cudaEvent_t get() const { return event_; }
    };

    double middle(std::vector<double> values)
    {
        const auto midpoint = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), midpoint, values.end());
        return values.size() % 2 ? *midpoint : (*std::max_element(values.begin(), midpoint) + *midpoint) / 2;
    }

    template<typename Action>
    double event_seconds(descartes_context& context, std::uint64_t samples, Action action)
    {
        timing_event first, last;
        action();
        context.work.synchronize();
        std::vector<double> times(samples);
        std::generate(times.begin(), times.end(),
            [first = first.get(), last = last.get(), work = context.work.handle(), action = std::ref(action)] {
            check(cudaEventRecord(first, work), "record first event");
            action.get()();
            check(cudaEventRecord(last, work), "record last event");
            check(cudaEventSynchronize(last), "wait last event");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, first, last), "cudaEventElapsedTime");
            if (ms <= 0)
                throw std::runtime_error{"calibration timer has insufficient resolution"};
            return static_cast<double>(ms) / 1000;
        });
        return middle(std::move(times));
    }

    __global__ void calibration_add(word* destination, int iterations)
    {
        const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
        device::coordinate<8> value{}, increment{};
        for (int w = 0; w < 8; ++w)
        {
            value.words[w] = static_cast<word>(index + 1 + w);
            increment.words[w] = ~static_cast<word>(index + w);
        }
        // Two dependent additions, 16 word steps per iteration. Values are unsigned residues.
        for (int i = 0; i < iterations; ++i)
        {
            device::add(value, increment);
            device::add(increment, value);
        }
        for (int w = 0; w < 8; ++w)
            destination[index * 8 + w] = value.words[w];
    }

    __global__ void calibration_copy(const word* source, word* destination, std::size_t size)
    {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
            destination[i] = source[i];
    }

    __global__ void calibration_empty() {}
}

extern "C" descartes_status descartes_calibrate_device(descartes_context* raw, std::uint64_t samples, descartes_calibration* rates)
{
    return guarded("descartes_calibrate_device", [raw, samples, rates] {
        if (samples == 0 || samples > 1000)
            throw std::invalid_argument{"calibration needs 1..1000 samples"};
        auto& context = *raw;
        constexpr std::size_t THREADS = 262144;
        constexpr std::size_t ELEMENTS = 4 * 1024 * 1024;
        constexpr std::size_t BYTES = ELEMENTS * sizeof(word);
        constexpr int ITERATIONS = 128;
        device_array<word> first{context.device_blocks, ELEMENTS}, second{context.device_blocks, ELEMENTS};
        check(cudaMemsetAsync(first.data(), 1, BYTES, context.work.handle()), "initialize calibration buffer");
        const double compute = event_seconds(
            context, samples,
            [work = context.work.handle(), destination = first.data(), blocks = THREADS / 256, iterations = ITERATIONS] {
                calibration_add<<<blocks, 256, 0, work>>>(destination, iterations);
                check(cudaGetLastError(), "calibration addition kernel");
            }
        );
        const double chain = event_seconds(context, samples, [work = context.work.handle(), destination = first.data()] {
            calibration_add<<<1, 1, 0, work>>>(destination, 16384);
            check(cudaGetLastError(), "calibration dependency chain");
        });
        std::array<word, 8> checked{};
        check(cudaMemcpy(checked.data(), first.data(), sizeof checked, cudaMemcpyDeviceToHost), "read calibration chain result");
        device::coordinate<8> expected{}, increment{};
        for (int w = 0; w < 8; ++w)
        {
            expected.words[w] = static_cast<word>(w + 1);
            increment.words[w] = ~static_cast<word>(w);
        }
        for (int i = 0; i < 16384; ++i)
        {
            device::add(expected, increment);
            device::add(increment, expected);
        }
        if (expected.words != checked)
            throw std::runtime_error{"calibration chain result differs from host arithmetic"};
        const double memory = event_seconds(
            context, samples,
            [work = context.work.handle(), source = first.data(), destination = second.data(), size = ELEMENTS] {
                calibration_copy<<<1024, 256, 0, work>>>(source, destination, size);
                check(cudaGetLastError(), "calibration memory kernel");
            }
        );
        std::vector<double> launches(samples);
        std::generate(launches.begin(), launches.end(), [work = std::ref(context.work)] {
            work.get().synchronize();
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < 128; ++j)
            {
                calibration_empty<<<1, 1, 0, work.get().handle()>>>();
                work.get().synchronize();
            }
            check(cudaGetLastError(), "calibration empty kernel");
            work.get().synchronize();
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 128;
        });
        pool_array<word, pinned_pool> pinned{context.pinned_blocks, ELEMENTS};
        word* host = pinned.data();
        std::memset(host, 1, BYTES);
        auto transfer = [
            work = std::ref(context.work), device = first.data(), host = host, samples = samples
        ](std::size_t bytes, cudaMemcpyKind kind) {
            const auto measure = [work = work, device = device, host = host, bytes = bytes, kind = kind] {
                work.get().synchronize();
                const auto start = std::chrono::steady_clock::now();
                check(cudaMemcpyAsync(kind == cudaMemcpyHostToDevice ? static_cast<void*>(device) : host,
                    kind == cudaMemcpyHostToDevice ? host : static_cast<void*>(device), bytes, kind, work.get().handle()), "calibration transfer");
                work.get().synchronize();
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            };
            measure(); // Warm up each transfer size and direction once.
            std::vector<double> times(samples);
            std::generate(times.begin(), times.end(), measure);
            return middle(std::move(times));
        };
        const double small_h2d = transfer(sizeof(word), cudaMemcpyHostToDevice);
        const double small_d2h = transfer(sizeof(word), cudaMemcpyDeviceToHost);
        const double large_h2d = transfer(BYTES, cudaMemcpyHostToDevice);
        const double large_d2h = transfer(BYTES, cudaMemcpyDeviceToHost);
        if (large_h2d <= small_h2d || large_d2h <= small_d2h)
            throw std::runtime_error{"nonpositive fitted transfer slope; repeat calibration"};
        const double bandwidth_h2d = (BYTES - sizeof(word)) / (large_h2d - small_h2d);
        const double bandwidth_d2h = (BYTES - sizeof(word)) / (large_d2h - small_d2h);
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, context.selected.ordinal), "calibration device properties");
        *rates = {THREADS * ITERATIONS * 16.0 / compute, 16384 * 16.0 / chain, 2.0 * BYTES / memory,
            middle(std::move(launches)), std::max(small_h2d, small_d2h), std::min(bandwidth_h2d, bandwidth_d2h),
            static_cast<std::uint64_t>(properties.warpSize)};
    });
}
