#ifndef DESCARTES_APPS_USAGE_HPP
#define DESCARTES_APPS_USAGE_HPP

#include "measurement/network.hpp"

#include <sys/resource.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

// The resource trace of one process (usage.csv, plots W7 and R7): CPU load and resident memory
// from process APIs (and /proc/self/statm on Linux), and the device's load and memory when a
// probe for it is given, sampled by a thread of its own while the measured runs go on.
namespace descartes_apps
{
    // One sample; a value the process cannot measure is NaN. Trivially copyable, for the gather.
    struct usage_sample
    {
        double elapsed_seconds;
        double cpu_busy_cores;
        double rss_mib;
        double device_busy_percent;
        double device_memory_mib;
        double network_sent_bytes_per_second;
        double network_received_bytes_per_second;
    };

    static_assert(std::is_trivially_copyable_v<usage_sample>);

    // The resource trace of a run: 50 ms apart, at most 100 000 samples (about 83 minutes).
    inline constexpr std::chrono::milliseconds USAGE_PERIOD{50};
    inline constexpr std::size_t USAGE_CAPACITY = 100'000;

    // A device's load and used memory now.
    struct device_usage
    {
        double busy_percent;
        double memory_mib;
    };

    // The probe of a process without a device.
    struct no_device
    {
        [[nodiscard]] std::optional<device_usage> operator()() const noexcept { return std::nullopt; }
    };

    namespace detail
    {
        // User plus system CPU time of this process, including all its threads.
        [[nodiscard]] inline double cpu_seconds() noexcept
        {
            ::rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage) != 0)
                return std::numeric_limits<double>::quiet_NaN();
            return static_cast<double>(usage.ru_utime.tv_sec) + static_cast<double>(usage.ru_stime.tv_sec)
                + (static_cast<double>(usage.ru_utime.tv_usec) + static_cast<double>(usage.ru_stime.tv_usec)) / 1'000'000.0;
        }

        // Current resident memory, not the peak resident size reported by getrusage.
        [[nodiscard]] inline double resident_mib()
        {
#if defined(__APPLE__)
            mach_task_basic_info_data_t info{};
            mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
            if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
                return std::numeric_limits<double>::quiet_NaN();
            return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
#elif defined(__linux__)
            std::ifstream file{"/proc/self/statm"};
            unsigned long long size = 0;
            unsigned long long resident = 0;
            const long page_size = ::sysconf(_SC_PAGESIZE);
            if (!(file >> size >> resident) || page_size <= 0)
                return std::numeric_limits<double>::quiet_NaN();
            return static_cast<double>(resident) * static_cast<double>(page_size) / (1024.0 * 1024.0);
#else
            return std::numeric_limits<double>::quiet_NaN();
#endif
        }
    } // namespace detail

    template<std::invocable Probe>
        requires std::same_as<std::invoke_result_t<Probe&>, std::optional<device_usage>>
    class usage_sampler
    {
    private:
        std::vector<usage_sample> samples_;
        std::exception_ptr failure_;
        std::mutex sleeping_;
        std::condition_variable wake_;
        bool stopping_ = false;
        std::thread thread_;

        void stop_sampling() {
            { std::lock_guard lock{sleeping_}; stopping_ = true; }
            wake_.notify_all();
            if (thread_.joinable()) thread_.join();
        }

    public:
        // Starts sampling every `period`, at most `capacity` samples (the trace allocates once).
        usage_sampler(Probe probe, std::chrono::milliseconds period, std::size_t capacity, bool network = false)
        {
            samples_.reserve(capacity);
            std::optional<infiniband_probe> counters;
            if (network)
                counters.emplace();
            thread_ = std::thread{[this, probe = std::move(probe), period = period, capacity = capacity, counters = std::move(counters)]() mutable {
                try
                {
                    if (counters)
                        (void)counters->sample(0);
                    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
                    double previous_cpu = detail::cpu_seconds();
                    std::chrono::steady_clock::time_point previous = start;
                    // A loop until the owner stops it: the thread's whole job.
                    while (samples_.size() != capacity)
                    {
                        {
                            std::unique_lock lock{sleeping_};
                            if (stopping_) break;
                            wake_.wait_for(lock, period, [this] { return stopping_; });
                        }
                        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
                        const double cpu = detail::cpu_seconds();
                        const double wall = std::chrono::duration<double>(now - previous).count();
                        const std::optional<device_usage> device = std::invoke(probe);
                        const std::optional<network_usage> traffic = counters ? counters->sample(wall) : std::nullopt;
                        constexpr double MISSING = std::numeric_limits<double>::quiet_NaN();
                        samples_.push_back({std::chrono::duration<double>(now - start).count(), wall > 0 ? (cpu - previous_cpu) / wall : 0,
                            detail::resident_mib(), device ? device->busy_percent : MISSING, device ? device->memory_mib : MISSING,
                            traffic ? traffic->sent_bytes_per_second : MISSING, traffic ? traffic->received_bytes_per_second : MISSING});
                        previous_cpu = cpu;
                        previous = now;
                    }
                }
                catch (...)
                {
                    failure_ = std::current_exception();
                }
            }};
        }

        ~usage_sampler() { stop_sampling(); }
        usage_sampler(const usage_sampler&) = delete;
        usage_sampler& operator=(const usage_sampler&) = delete;

        // Stops the thread and gives the trace, which it no longer writes.
        [[nodiscard]] std::span<const usage_sample> finish() &
        {
            stop_sampling();
            if (failure_)
                std::rethrow_exception(failure_);
            return samples_;
        }
        std::span<const usage_sample> finish() && = delete;
    };
} // namespace descartes_apps

#endif // DESCARTES_APPS_USAGE_HPP
