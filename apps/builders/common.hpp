#ifndef DESCARTES_APPS_BUILDERS_COMMON_HPP
#define DESCARTES_APPS_BUILDERS_COMMON_HPP

#include "input.hpp"
#include "result_options.hpp"
#include "measurement/sampler.hpp"

#include <concepts>
#include <memory_resource>
#include <optional>
#include <ranges>
#include <utility>

namespace descartes_apps
{
    // The host memory a device writes into without staging; new and delete without one.
    template<typename Device>
    [[nodiscard]] std::pmr::memory_resource& host_memory_of(Device& device)
    {
        if constexpr (requires { { device.host_memory() } -> std::same_as<std::pmr::memory_resource&>; })
            return device.host_memory();
        else
            return *std::pmr::new_delete_resource();
    }

    // The usage probe of a device that reports its load (cuda_device::load).
    template<typename Device>
    struct device_probe
    {
        const Device* device;

        [[nodiscard]] std::optional<device_usage> operator()() const
        {
            const std::optional load = device->load();
            if (!load)
                return std::nullopt;
            return device_usage{load->busy_percent, load->memory_mib};
        }
    };

    // What the usage sampler asks a device: its load when it reports one, nothing otherwise.
    template<typename Device>
    [[nodiscard]] auto usage_probe_of(Device& device) noexcept
    {
        if constexpr (requires(const Device& observed) { observed.load(); })
            return device_probe<Device>{&device};
        else
            return no_device{};
    }

    // verify for records and verify_one for deltas (theorems 6 and 7 of test_generation).
    template<int W, std::ranges::input_range Values>
    ball::verdict verified(const ball::quadruple<W>& b0, std::size_t radius, Values&& values)
    {
        if constexpr (std::same_as<std::ranges::range_value_t<Values>, ball::record<W>>)
            return ball::verify(b0, radius, std::forward<Values>(values));
        else
            return ball::verify_one(b0, radius, std::forward<Values>(values));
    }

} // namespace descartes_apps

#endif
