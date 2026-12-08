#ifndef DESCARTES_ORBIT_BALL_PHASES_HPP
#define DESCARTES_ORBIT_BALL_PHASES_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>

// Where the time of a device program goes (plot R6): kernels and host-device transfers are
// timed at the device; host preparation is the rest of the timed region.
namespace descartes_orbit_ball
{
    enum class phase
    {
        KERNEL,
        TRANSFER,
        NETWORK,
    };

    class phase_times
    {
    private:
        std::array<std::chrono::steady_clock::duration, 3> spent_{};

    public:
        template<std::invocable Action>
        decltype(auto) measure(phase part, Action&& action)
        {
            const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            // Recorded on every exit, so that a throwing step is still counted.
            const struct recorder
            {
                phase_times& times;
                phase part;
                std::chrono::steady_clock::time_point start;
                ~recorder() { times.spent_[static_cast<std::size_t>(part)] += std::chrono::steady_clock::now() - start; }
            } record{*this, part, start};
            return std::invoke(std::forward<Action>(action));
        }

        [[nodiscard]] std::chrono::duration<double> seconds(phase part) const noexcept
        {
            return spent_[static_cast<std::size_t>(part)];
        }

        void reset() noexcept { spent_ = {}; }
    };

    // Layers whose calls are timed: load and store as transfers, expand as a kernel.
    template<typename Layers>
    class timed_layers
    {
    private:
        Layers layers_;
        phase_times* times_;

    public:
        timed_layers(Layers layers, phase_times& times) : layers_{std::move(layers)}, times_{&times} {}

        template<typename Entries>
        void load(std::size_t layer, Entries&& from)
        {
            times_->measure(phase::TRANSFER, [this, layer = layer, from = std::ref(from)] { layers_.load(layer, from.get()); });
        }

        void expand(const layer_step& step)
        {
            times_->measure(phase::KERNEL, [this, step = step] { layers_.expand(step); });
        }

        template<typename Entries>
        void store(std::size_t layer, Entries&& to)
        {
            times_->measure(phase::TRANSFER, [this, layer = layer, to = std::ref(to)] { layers_.store(layer, to.get()); });
        }
    };

    // A device whose layers are timed into `times`; it borrows the device and the times.
    template<typename Device>
    class timed_device
    {
    private:
        Device* device_;
        phase_times* times_;

    public:
        timed_device(Device& device, phase_times& times) noexcept : device_{&device}, times_{&times} {}

        template<int W>
        [[nodiscard]] auto make_record_layers(std::size_t capacity, const descent_result& special)
        {
            using layers = decltype(device_->template make_record_layers<W>(capacity, special));
            return timed_layers<layers>{device_->template make_record_layers<W>(capacity, special), *times_};
        }

        template<int W>
        [[nodiscard]] auto make_coordinate_layers(std::size_t capacity, const descent_result& special)
        {
            using layers = decltype(device_->template make_coordinate_layers<W>(capacity, special));
            return timed_layers<layers>{device_->template make_coordinate_layers<W>(capacity, special), *times_};
        }
    };
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_PHASES_HPP
