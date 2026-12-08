#ifndef DESCARTES_ORBIT_BALL_BLOCKS_HPP
#define DESCARTES_ORBIT_BALL_BLOCKS_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/layout.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <iterator>
#include <ranges>
#include <stdexcept>

namespace descartes_orbit_ball
{
    // The positions begin..end-1 of a layer that one process holds.
    struct [[nodiscard]] index_block
    {
        std::size_t begin;
        std::size_t end;

        [[nodiscard]] constexpr std::size_t size() const noexcept { return end - begin; }
        [[nodiscard]] constexpr bool operator==(const index_block& other) const = default;
    };

    // The block of process r of P in a layer of M records: o_r = r floor(M/P) + min(r, M mod P)
    // (lemma on the index partition, section M8.1).
    constexpr index_block even_block(std::size_t records, std::size_t processes, std::size_t rank) noexcept
    {
        const std::size_t share = records / processes;
        const std::size_t rest = records % processes;
        return {rank * share + std::min(rank, rest), (rank + 1) * share + std::min(rank + 1, rest)};
    }

    // The block of layer l + 1 that the new candidates of a block of layer l >= delta occupy:
    // o_{l+1,r} = pi_l(h_l o_{l,r}) (step 16 of section M8, lemma M12).
    constexpr index_block children_block(const ball_layout& layout, std::size_t layer, const index_block& parents) noexcept
    {
        const std::size_t children = static_cast<std::size_t>(fanout(layer));
        return {layout.position(layer, children * parents.begin), layout.position(layer, children * parents.end)};
    }

    // P processes and the balance c of section M8.
    class [[nodiscard]] distribution
    {
    private:
        std::size_t processes_;
        std::size_t balance_;

    public:
        // Throws std::invalid_argument unless P >= 1 and c >= 1.
        constexpr distribution(std::size_t processes, std::size_t balance) : processes_{processes}, balance_{balance}
        {
            if (processes == 0 || balance == 0)
                throw std::invalid_argument{"a distribution needs P >= 1 and c >= 1"};
        }

        [[nodiscard]] constexpr std::size_t processes() const noexcept { return processes_; }

        [[nodiscard]] constexpr std::size_t balance() const noexcept { return balance_; }

        // delta = min({l : |L_l| >= cP} U {d}).
        [[nodiscard]] constexpr std::size_t split_layer(const ball_layout& layout) const noexcept
        {
            if (balance_ > std::numeric_limits<std::size_t>::max() / processes_)
                return layout.radius();
            const std::ranges::iota_view<std::size_t, std::size_t> layers{0, layout.radius()};
            const std::input_iterator auto found = std::ranges::find_if(layers,
                [layout = std::cref(layout), threshold = balance_ * processes_](std::size_t layer) {
                    return layout.get().layer_size(layer) >= threshold;
                });
            return found == layers.end() ? layout.radius() : *found;
        }

        // The block of process r in a layer l <= delta (step 10 of section M8).
        [[nodiscard]] constexpr index_block initial_block(const ball_layout& layout, std::size_t layer, std::size_t rank) const noexcept
        {
            return even_block(layout.layer_size(layer), processes_, rank);
        }
    };
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_BLOCKS_HPP
