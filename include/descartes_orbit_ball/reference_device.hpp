#ifndef DESCARTES_ORBIT_BALL_REFERENCE_DEVICE_HPP
#define DESCARTES_ORBIT_BALL_REFERENCE_DEVICE_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

// A device on the host: the layers are host memory and a launch runs its iterations one
// after another. It lets the device programs and the distributed program run where there
// is no GPU; it measures nothing about a GPU.
namespace descartes_orbit_ball
{
    namespace detail
    {
        // Layer l lives in slot l mod 2, as F_l and F_{l+1} alternate.
        [[nodiscard]] constexpr std::size_t slot_of(std::size_t layer) noexcept { return layer % 2; }
    } // namespace detail

    template<int W>
    class reference_record_layers
    {
    private:
        std::array<std::vector<record<W>>, 2> layers_;
        descent_result special_;

    public:
        reference_record_layers(std::size_t capacity, const descent_result& special)
            : layers_{std::vector<record<W>>(capacity), std::vector<record<W>>(capacity)}, special_{special}
        {
        }

        void load(std::size_t layer, std::span<const record<W>> from)
        {
            std::ranges::copy(from, layers_[detail::slot_of(layer)].begin());
        }

        void expand(const layer_step& step)
        {
            const std::span<const record<W>> parents = layers_[detail::slot_of(step.layer)];
            const std::span<record<W>> children = layers_[detail::slot_of(step.layer + 1)];
            std::ranges::for_each(std::views::iota(step.first_candidate, step.first_candidate + step.candidates),
                [step = step, special = std::cref(special_), parents = parents, children = children](std::size_t g) {
                    expand_record(step, special.get(), parents, children, g);
                });
        }

        void store(std::size_t layer, std::span<record<W>> to) const
        {
            std::ranges::copy(layers_[detail::slot_of(layer)] | std::views::take(to.size()), to.begin());
        }
    };

    template<int W>
    class reference_coordinate_layers
    {
    private:
        std::array<std::vector<labelled_quadruple<W>>, 2> layers_;
        // Delta of the newest layer, the one the last launch wrote.
        std::vector<fixed_integer<W>> deltas_;
        std::size_t newest_ = 0;
        descent_result special_;

    public:
        reference_coordinate_layers(std::size_t capacity, const descent_result& special)
            : layers_{std::vector<labelled_quadruple<W>>(capacity), std::vector<labelled_quadruple<W>>(capacity)},
              deltas_(capacity), special_{special}
        {
        }

        void load(std::size_t layer, std::span<const labelled_quadruple<W>> from)
        {
            std::ranges::copy(from, layers_[detail::slot_of(layer)].begin());
        }

        void expand(const layer_step& step)
        {
            const std::span<const labelled_quadruple<W>> parents = layers_[detail::slot_of(step.layer)];
            const std::span<labelled_quadruple<W>> children = layers_[detail::slot_of(step.layer + 1)];
            std::ranges::for_each(std::views::iota(step.first_candidate, step.first_candidate + step.candidates),
                [step = step, special = std::cref(special_), parents = parents, children = children, deltas = std::span{deltas_}](std::size_t g) {
                    expand_coordinate(step, special.get(), parents, children, deltas, g);
                });
            newest_ = step.layer + 1;
        }

        // The deltas of the newest layer (step 16 of section A3.3); the device keeps no older ones.
        void store(std::size_t layer, std::span<fixed_integer<W>> to) const
        {
            if (layer != newest_)
                throw std::logic_error{"only the newest layer's deltas are on the device"};
            std::ranges::copy(deltas_ | std::views::take(to.size()), to.begin());
        }
    };

    class reference_device
    {
    public:
        template<int W>
        [[nodiscard]] reference_record_layers<W> make_record_layers(std::size_t capacity, const descent_result& special) const
        {
            return {capacity, special};
        }

        template<int W>
        [[nodiscard]] reference_coordinate_layers<W> make_coordinate_layers(std::size_t capacity, const descent_result& special) const
        {
            return {capacity, special};
        }
    };
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_REFERENCE_DEVICE_HPP
