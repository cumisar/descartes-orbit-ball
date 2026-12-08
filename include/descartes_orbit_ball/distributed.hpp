#ifndef DESCARTES_ORBIT_BALL_DISTRIBUTED_HPP
#define DESCARTES_ORBIT_BALL_DISTRIBUTED_HPP

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/detail/process_layout.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// The distributed program of section M8 and its one-coordinate form (section A3.4), for one
// process: the communication (the broadcast of step 1 and the optional gather) is the
// caller's, in mpi.hpp, so that a gather is timed apart from the construction.
namespace descartes_orbit_ball
{
    // The input of step 1 as one message of fixed size: W, d and the 4W words of b0.
    struct [[nodiscard]] input_message
    {
        word words;
        word radius;
        std::array<word, 4 * MAX_WORDS> coordinates;

        template<int W>
        [[nodiscard]] static constexpr input_message of(const quadruple<W>& b0, std::size_t radius) noexcept
        {
            input_message message{static_cast<word>(W), radius, {}};
            std::ranges::copy(b0 | std::views::transform(&fixed_integer<W>::words) | std::views::join, message.coordinates.begin());
            return message;
        }

        template<int W>
        [[nodiscard]] constexpr quadruple<W> root() const noexcept
        {
            quadruple<W> b0;
            std::ranges::copy(coordinates | std::views::take(4 * W), (b0 | std::views::transform(&fixed_integer<W>::words) | std::views::join).begin());
            return b0;
        }
    };

    // The records process r holds: its blocks' sizes summed, and the root alone (on process 0)
    // for b0 = b^(0).
    template<int W>
    [[nodiscard]] constexpr std::size_t process_entries(const quadruple<W>& b0, std::size_t radius, const distribution& split, std::size_t rank)
    {
        if (b0 == quadruple<W>{})
            return rank == 0 ? 1 : 0;
        const ball_layout layout{radius, descent(b0, radius)};
        return process_layout{layout, split, rank}.entries();
    }

    // Steps 2-25 of section M8 for process r, after the broadcast: its records of every layer,
    // unranked up to layer delta and expanded on its device after it, written into the caller's
    // contiguous range of at least process_entries(b0, d, split, r) records by layer and then
    // position; throws std::length_error for a shorter range.
    template<int W, layer_device<W> Device, std::ranges::contiguous_range Destination>
        requires std::ranges::sized_range<Destination> && std::ranges::output_range<Destination, record<W>>
        && std::same_as<std::ranges::range_value_t<Destination>, record<W>>
    std::ranges::borrowed_iterator_t<Destination> build_process_ball(Device& device, const quadruple<W>& b0, std::size_t radius,
        const distribution& split, std::size_t rank, Destination&& destination)
    {
        const bool zero_orbit = b0 == quadruple<W>{};
        const descent_result special = zero_orbit ? descent_result{} : descent(b0, radius);
        const ball_layout layout{zero_orbit ? 0 : radius, special};
        const process_layout where{layout, split, rank};
        const std::size_t entries = where.entries();
        if (std::ranges::size(destination) < entries)
            throw std::length_error{"the destination holds fewer records than the process's blocks"};
        const std::span<record<W>> records{std::ranges::data(destination), entries};
        const auto layer_records = [records = records, where = std::cref(where)](std::size_t layer) {
            return records.subspan(where.get().offset(layer), where.get().block(layer).size());
        };

        // M8 un-ranks every assigned record up to the split layer, then expands only local parents.
        std::ranges::for_each(std::views::iota(std::size_t{0}, where.split_layer() + 1),
            [where = std::cref(where), layout = std::cref(layout), b0 = std::cref(b0), layer_records = layer_records](std::size_t layer) {
                const auto block = where.get().block(layer);
                std::ranges::transform(std::views::iota(block.begin, block.end), layer_records(layer).begin(),
                    [layout = layout, b0 = b0, layer = layer](std::size_t position) {
                        return unrank(layout.get(), b0.get(), layer, position);
                    });
            });
        const auto capacity = where.split_layer() < layout.radius() ? where.widest_block() : 0;
        if (capacity != 0)
        {
            auto layers = device.template make_record_layers<W>(capacity, special);
            layers.load(where.split_layer(), layer_records(where.split_layer()));
            std::ranges::for_each(std::views::iota(where.split_layer(), layout.radius()),
                [layers = std::ref(layers), layout = std::cref(layout), where = std::cref(where), layer_records = layer_records](std::size_t layer) {
                    layers.get().expand(block_layer(layout.get(), layer, where.get().block(layer), where.get().block(layer + 1)));
                    layers.get().store(layer + 1, layer_records(layer + 1));
                });
        }
        if constexpr (std::ranges::borrowed_range<Destination>)
            return std::ranges::begin(destination) + static_cast<std::ranges::range_difference_t<Destination>>(entries);
        else
            return std::ranges::dangling{};
    }

    // The process's deltas: its records past the root, layers 1..d.
    template<int W>
    [[nodiscard]] constexpr std::size_t process_deltas(const quadruple<W>& b0, std::size_t radius, const distribution& split, std::size_t rank)
    {
        if (b0 == quadruple<W>{})
            return 0;
        const ball_layout layout{radius, descent(b0, radius)};
        const process_layout where{layout, split, rank};
        return where.entries() - where.block(0).size();
    }

    // The distributed program with the one-coordinate output of section A3.4 for process r: it
    // writes the deltas of its blocks of layers 1..d, by layer and then position, to the output
    // iterator and returns the iterator past them.
    template<int W, layer_device<W> Device, std::output_iterator<const fixed_integer<W>&> Out>
    Out build_process_deltas(Device& device, const quadruple<W>& b0, std::size_t radius, const distribution& split,
        std::size_t rank, Out out)
    {
        if (b0 == quadruple<W>{})
            return out;
        const descent_result special = descent(b0, radius);
        const ball_layout layout{radius, special};
        const process_layout where{layout, split, rank};
        const std::size_t first_device_layer = where.split_layer();
        const auto capacity = first_device_layer < radius ? where.widest_block() : 0;
        // Keep the split layer only when it will seed a device expansion.
        std::vector<labelled_quadruple<W>> split_layer;
        if (capacity != 0)
            split_layer.reserve(where.block(first_device_layer).size());
        if (capacity != 0 && first_device_layer == 0)
            split_layer.push_back(labelled(root_record(b0)));
        std::ranges::for_each(std::views::iota(std::size_t{1}, first_device_layer + 1),
            [where = std::cref(where), layout = std::cref(layout), b0 = std::cref(b0), out = std::ref(out),
             split_layer = std::ref(split_layer), seed = capacity != 0 ? first_device_layer : 0](std::size_t layer) {
                const auto block = where.get().block(layer);
                auto records = std::views::iota(block.begin, block.end)
                    | std::views::transform([layout = layout, b0 = b0, layer = layer](std::size_t position) {
                          return unrank(layout.get(), b0.get(), layer, position);
                      });
                const auto write_delta = [out = out](const record<W>& entry) { *out.get()++ = entry.coordinates[entry.label]; };
                if (layer == seed)
                    std::ranges::for_each(records, [split_layer = split_layer, write_delta = write_delta](const record<W>& entry) {
                        split_layer.get().push_back(labelled(entry));
                        write_delta(entry);
                    });
                else
                    std::ranges::for_each(records, write_delta);
            });
        if (capacity == 0)
            return out;

        auto layers = device.template make_coordinate_layers<W>(capacity, special);
        layers.load(first_device_layer, split_layer);
        std::vector<fixed_integer<W>> deltas(capacity);
        std::ranges::for_each(std::views::iota(first_device_layer, radius),
            [layers = std::ref(layers), layout = std::cref(layout), where = std::cref(where),
             deltas = std::span{deltas}, out = std::ref(out)](std::size_t layer) {
                layers.get().expand(block_layer(layout.get(), layer, where.get().block(layer), where.get().block(layer + 1)));
                const auto arrived = deltas.first(where.get().block(layer + 1).size());
                layers.get().store(layer + 1, arrived);
                out.get() = std::ranges::copy(arrived, std::move(out.get())).out;
            });
        return out;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_DISTRIBUTED_HPP
