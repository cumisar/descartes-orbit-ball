#ifndef DESCARTES_ORBIT_BALL_DISTRIBUTED_GATHER_HPP
#define DESCARTES_ORBIT_BALL_DISTRIBUTED_GATHER_HPP

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/distributed.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/process_group.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>

// The communication of the distributed program (section M8) over any process group: the
// broadcast of step 1 and the optional gather of steps 26-30, one gather per layer (theorem A6).
namespace descartes_orbit_ball
{
    // Step 1: every process receives (b0, d) from process 0 as one message.
    template<process_group Group>
    [[nodiscard]] input_message broadcast_input(const Group& processes, const std::optional<input_message>& on_root)
    {
        input_message message = on_root.value_or(input_message{});
        processes.broadcast(std::span{&message, 1}, 0);
        return message;
    }

    namespace detail
    {
        // Gathers the slice of each layer: process r's block of layer l, at its offset among the
        // values of r, goes to the values of layer l in rank order on process 0.
        template<process_group Group, message Value>
        void gather_layers(const Group& processes, std::size_t first_layer, std::size_t radius, const process_layout& where,
            std::span<const Value> local, std::size_t local_skip, std::span<Value> all, const ball_layout& layout, std::size_t all_skip)
        {
            std::ranges::for_each(std::views::iota(first_layer, radius + 1),
                [processes = std::cref(processes), where = std::cref(where), local = local, local_skip = local_skip, all = all,
                    layout = std::cref(layout), all_skip = all_skip](std::size_t layer) {
                    const std::span<const Value> mine = local.subspan(where.get().offset(layer) - local_skip, where.get().block(layer).size());
                    const std::span<Value> layer_values = processes.get().rank() == 0
                        ? all.subspan(layout.get().layer_start(layer) - all_skip, layout.get().layer_size(layer))
                        : std::span<Value>{};
                    processes.get().gather(mine, layer_values, 0);
                });
        }
    } // namespace detail

    // Steps 26-30: process 0 receives (N_i) in `all` (m records there, empty elsewhere) from
    // every process's records; collective.
    template<int W, process_group Group>
    void gather_ball(const Group& processes, const quadruple<W>& b0, std::size_t radius, const distribution& split,
        std::span<const record<W>> local, std::span<record<W>> all)
    {
        const std::size_t rank = static_cast<std::size_t>(processes.rank());
        if (b0 == quadruple<W>{})
        {
            if (rank == 0)
                std::ranges::copy(local, all.begin());
            return;
        }
        const ball_layout layout{radius, descent(b0, radius)};
        const process_layout where{layout, split, rank};
        detail::gather_layers(processes, 0, radius, where, local, 0, all, layout, 0);
    }

    // Steps 26-30 of section A3.4: process 0 receives delta_1, ..., delta_{m-1} in `all`.
    template<int W, process_group Group>
    void gather_deltas(const Group& processes, const quadruple<W>& b0, std::size_t radius, const distribution& split,
        std::span<const fixed_integer<W>> local, std::span<fixed_integer<W>> all)
    {
        if (b0 == quadruple<W>{} || radius == 0)
            return;
        const std::size_t rank = static_cast<std::size_t>(processes.rank());
        const ball_layout layout{radius, descent(b0, radius)};
        const process_layout where{layout, split, rank};
        // The root has no delta: the deltas of layer l start at a_l - 1 overall and at the
        // block offset minus the process's share of layer 0.
        detail::gather_layers(processes, 1, radius, where, local, where.block(0).size(), all, layout, 1);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_DISTRIBUTED_GATHER_HPP
