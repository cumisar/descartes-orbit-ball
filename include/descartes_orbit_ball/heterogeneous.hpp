#ifndef DESCARTES_ORBIT_BALL_HETEROGENEOUS_HPP
#define DESCARTES_ORBIT_BALL_HETEROGENEOUS_HPP

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

// The programs for a device (sections M7 and A3.3) and what they ask of the device. A device
// holds two layers, numbered as the listings number F_l and F_{l+1}, and runs the kernel.
namespace descartes_orbit_ball
{
    // One kernel launch (steps 11 and 17 of sections M7 and M8): layer l, a_l, h_l, the offsets
    // u = o_{l,r} and v = o_{l+1,r}, and the candidate numbers it covers.
    struct [[nodiscard]] layer_step
    {
        std::size_t layer;
        std::size_t layer_start;
        std::size_t fanout;
        std::size_t parent_offset;
        std::size_t child_offset;
        std::size_t first_candidate;
        std::size_t candidates;
    };

    // Every candidate of layer l (step 11 of section M7).
    [[nodiscard]] constexpr layer_step whole_layer(const ball_layout& layout, std::size_t layer) noexcept
    {
        return {layer, layout.layer_start(layer), static_cast<std::size_t>(fanout(layer)), 0, 0, 0, layout.candidates(layer)};
    }

    // The candidates of a process's block of parents (steps 17-18 of section M8).
    [[nodiscard]] constexpr layer_step block_layer(
        const ball_layout& layout, std::size_t layer, const index_block& parents, const index_block& children) noexcept
    {
        const std::size_t children_per_parent = static_cast<std::size_t>(fanout(layer));
        return {layer, layout.layer_start(layer), children_per_parent, parents.begin, children.begin,
            children_per_parent * parents.begin, children_per_parent * parents.size()};
    }

    // pi_l(g) from l_* and E alone, as the kernel computes it (lemma M11).
    [[nodiscard]] constexpr std::size_t candidate_position(const descent_result& special, std::size_t layer, std::size_t candidate) noexcept
    {
        if (special.layer != layer)
            return candidate;
        const std::span<const std::size_t> numbers = special.excluded.numbers();
        return candidate - static_cast<std::size_t>(std::ranges::distance(numbers.begin(), std::ranges::lower_bound(numbers, candidate)));
    }

    // The candidate g of a launch (steps 13-15): its parent, label and quadruple, and whether it is new.
    template<int W>
    struct [[nodiscard]] layer_candidate
    {
        quadruple<W> coordinates;
        int label;
        std::size_t parent;
        bool fresh;
    };

    template<int W>
    [[nodiscard]] constexpr layer_candidate<W> candidate_of(const layer_step& step, const quadruple<W>& parent, word excluded, std::size_t g) noexcept
    {
        const int label = reflection_label(static_cast<int>(g % step.fanout), static_cast<int>(excluded));
        layer_candidate<W> result{parent, label, step.layer_start + g / step.fanout, false};
        const fixed_integer<W> image = reflected_coordinate(parent, sum(parent), label);
        result.fresh = image != parent[label];
        result.coordinates[label] = image;
        return result;
    }

    // Steps 12-16 of section M7 for candidate g, on the host: a new candidate is written as
    // (C, l + 1, a_l + floor(g/h), j) at position pi_l(g) - v.
    template<int W>
    constexpr void expand_record(const layer_step& step, const descent_result& special, std::span<const record<W>> parents,
        std::span<record<W>> children, std::size_t g) noexcept
    {
        const record<W>& parent = parents[g / step.fanout - step.parent_offset];
        const layer_candidate<W> next = candidate_of(step, parent.coordinates, parent.label, g);
        if (next.fresh)
            children[candidate_position(special, step.layer, g) - step.child_offset] =
                {next.coordinates, step.layer + 1, next.parent, static_cast<word>(next.label)};
    }

    // Step 14 of section A3.3 for candidate g, on the host: a new candidate writes (C, j) and C_j.
    template<int W>
    constexpr void expand_coordinate(const layer_step& step, const descent_result& special,
        std::span<const labelled_quadruple<W>> parents, std::span<labelled_quadruple<W>> children,
        std::span<fixed_integer<W>> deltas, std::size_t g) noexcept
    {
        const labelled_quadruple<W>& parent = parents[g / step.fanout - step.parent_offset];
        const layer_candidate<W> next = candidate_of(step, parent.coordinates, parent.excluded_label, g);
        if (!next.fresh)
            return;
        const std::size_t slot = candidate_position(special, step.layer, g) - step.child_offset;
        children[slot] = {next.coordinates, static_cast<word>(next.label)};
        deltas[slot] = next.coordinates[next.label];
    }

    // Two device layers of full records (section M7): F_l is layer l.
    template<typename Layers, int W>
    concept record_layer_pair = requires(Layers& layers, std::size_t layer, std::span<const record<W>> from,
        std::span<record<W>> to, const layer_step& step) {
        layers.load(layer, from);
        layers.expand(step);
        layers.store(layer, to);
    };

    // Two device layers of quadruples with excluded labels, and the replaced coordinates of the
    // newer one (section A3.3): G_l and Delta_l.
    template<typename Layers, int W>
    concept coordinate_layer_pair = requires(Layers& layers, std::size_t layer, std::span<const labelled_quadruple<W>> from,
        std::span<fixed_integer<W>> to, const layer_step& step) {
        layers.load(layer, from);
        layers.expand(step);
        layers.store(layer, to);
    };

    // A device that makes layer pairs of a capacity for W-word coordinates, given (l_*, E) (step 9).
    template<typename Device, int W>
    concept layer_device = requires(Device& device, std::size_t capacity, const descent_result& special) {
        { device.template make_record_layers<W>(capacity, special) } -> record_layer_pair<W>;
        { device.template make_coordinate_layers<W>(capacity, special) } -> coordinate_layer_pair<W>;
    };

    // The GPU program of section M7. It writes N_0, ..., N_{m-1} into the caller's contiguous
    // range of at least m records and returns the end of what it wrote; throws
    // std::length_error for a shorter range.
    template<int W, layer_device<W> Device, std::ranges::contiguous_range Destination>
        requires std::ranges::sized_range<Destination> && std::ranges::output_range<Destination, record<W>>
        && std::same_as<std::ranges::range_value_t<Destination>, record<W>>
    std::ranges::borrowed_iterator_t<Destination> build_ball_on(Device& device, const quadruple<W>& b0, std::size_t radius,
        Destination&& destination)
    {
        const bool expand_layers = b0 != quadruple<W>{} && radius != 0;
        const descent_result special = expand_layers ? descent(b0, radius) : descent_result{};
        const ball_layout layout{expand_layers ? radius : 0, special};
        if (std::ranges::size(destination) < layout.entries())
            throw std::length_error{"the destination holds fewer than m records"};
        const std::span<record<W>> records{std::ranges::data(destination), static_cast<std::size_t>(std::ranges::size(destination))};
        // Steps 1 and 8: the root, and for b0 = b^(0) the root alone.
        records.front() = root_record(b0);
        if (expand_layers)
        {
            // Step 9; layers do not shrink (proof of theorem A5), so L_d bounds both.
            record_layer_pair<W> auto layers = device.template make_record_layers<W>(layout.layer_size(radius), special);
            layers.load(0, records.first(1));
            // Steps 10-18.
            std::ranges::for_each(std::views::iota(std::size_t{0}, radius),
                [layers = std::ref(layers), layout = std::cref(layout), records = records](std::size_t layer) {
                    const auto& shape = layout.get();
                    layers.get().expand(whole_layer(shape, layer));
                    layers.get().store(layer + 1, records.subspan(shape.layer_start(layer + 1), shape.layer_size(layer + 1)));
                });
        }
        if constexpr (std::ranges::borrowed_range<Destination>)
            return std::ranges::begin(destination) + static_cast<std::ranges::range_difference_t<Destination>>(layout.entries());
        else
            return std::ranges::dangling{};
    }

    // The GPU program with the one-coordinate output of section A3.3: it writes delta_1, ...,
    // delta_{m-1} to the output iterator in record order and returns the iterator past them.
    // The deltas of a layer reach the host through a buffer of |L_d| coordinates.
    template<int W, layer_device<W> Device, std::output_iterator<const fixed_integer<W>&> Out>
    Out build_coordinate_ball_on(Device& device, const quadruple<W>& b0, std::size_t radius, Out out)
    {
        if (b0 == quadruple<W>{} || radius == 0)
            return out;
        const descent_result special = descent(b0, radius);
        const ball_layout layout{radius, special};
        coordinate_layer_pair<W> auto layers = device.template make_coordinate_layers<W>(layout.layer_size(radius), special);
        const std::array<labelled_quadruple<W>, 1> root{{{b0, ROOT_LABEL}}};
        layers.load(0, root);
        std::vector<fixed_integer<W>> deltas(layout.layer_size(radius));
        std::ranges::for_each(std::views::iota(std::size_t{0}, radius),
            [layers = std::ref(layers), layout = std::cref(layout), deltas = std::span{deltas}, out = std::ref(out)](std::size_t layer) {
                layers.get().expand(whole_layer(layout.get(), layer));
                const auto arrived = deltas.first(layout.get().layer_size(layer + 1));
                layers.get().store(layer + 1, arrived);
                out.get() = std::ranges::copy(arrived, std::move(out.get())).out;
            });
        return out;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_HETEROGENEOUS_HPP
