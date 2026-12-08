#ifndef DESCARTES_ORBIT_BALL_PROCESS_LAYOUT_HPP
#define DESCARTES_ORBIT_BALL_PROCESS_LAYOUT_HPP

#include "descartes_orbit_ball/blocks.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <numeric>
#include <ranges>
#include <span>

namespace descartes_orbit_ball
{
    // Where a process's blocks lie: its block of each layer (steps 10 and 16) and where that
    // block starts among its records, which are kept by layer and then by position.
    class [[nodiscard]] process_layout
    {
    private:
        std::size_t radius_;
        std::size_t split_layer_;
        std::array<index_block, MAX_RADIUS + 1> blocks_{};
        std::array<std::size_t, MAX_RADIUS + 2> offsets_{};

    public:
        constexpr process_layout(const ball_layout& layout, const distribution& split, std::size_t rank)
            : radius_{layout.radius()}, split_layer_{split.split_layer(layout)}
        {
            const std::span<index_block> blocks = std::span{blocks_}.first(radius_ + 1);
            std::ranges::transform(std::views::iota(std::size_t{0}, split_layer_ + 1), blocks.begin(),
                [layout = std::cref(layout), split = std::cref(split), rank = rank](std::size_t layer) {
                    return split.get().initial_block(layout.get(), layer, rank);
                });
            std::ranges::for_each(std::views::iota(split_layer_, radius_),
                [blocks = blocks, layout = std::cref(layout)](std::size_t layer) {
                    blocks[layer + 1] = children_block(layout.get(), layer, blocks[layer]);
                });
            std::ranges::transform(blocks, offsets_.begin() + 1, &index_block::size);
            std::partial_sum(offsets_.begin() + 1, offsets_.begin() + static_cast<std::ptrdiff_t>(radius_ + 2), offsets_.begin() + 1);
        }

        [[nodiscard]] constexpr std::size_t split_layer() const noexcept { return split_layer_; }

        [[nodiscard]] constexpr index_block block(std::size_t layer) const noexcept { return blocks_[layer]; }

        // Where layer l's block starts among the process's records.
        [[nodiscard]] constexpr std::size_t offset(std::size_t layer) const noexcept { return offsets_[layer]; }

        // The records of the process in all layers.
        [[nodiscard]] constexpr std::size_t entries() const noexcept { return offsets_[radius_ + 1]; }

        // The largest block of layers delta..d: what the device holds per layer.
        [[nodiscard]] constexpr std::size_t widest_block() const noexcept
        {
            return std::ranges::max(std::span{blocks_}.subspan(split_layer_, radius_ + 1 - split_layer_)
                | std::views::transform(&index_block::size));
        }
    };
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_PROCESS_LAYOUT_HPP
