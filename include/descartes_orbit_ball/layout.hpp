#ifndef DESCARTES_ORBIT_BALL_LAYOUT_HPP
#define DESCARTES_ORBIT_BALL_LAYOUT_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>

namespace descartes_orbit_ball
{
    // The largest radius whose ball can be counted: m <= 2 3^d - 1 (theorem M2).
    inline constexpr std::size_t MAX_RADIUS = 39;

    namespace detail
    {
        // The layer sizes use powers of three independent of the input.
        inline constexpr auto THREE_POWERS = [] {
            std::array<std::size_t, MAX_RADIUS + 2> powers;
            powers.fill(3);
            powers.front() = 1;
            std::partial_sum(powers.begin(), powers.end(), powers.begin(), std::multiplies<>{});
            return powers;
        }();
    } // namespace detail

    [[nodiscard]] constexpr std::size_t power_of_three(std::size_t exponent) noexcept
    {
        if (exponent < detail::THREE_POWERS.size())
            return detail::THREE_POWERS[exponent];
        std::size_t result = 1;
        for (std::size_t i = 0; i < exponent; ++i) result *= 3;
        return result;
    }

    static_assert(power_of_three(MAX_RADIUS) <= std::numeric_limits<std::size_t>::max() / 2
        && power_of_three(MAX_RADIUS + 1) > std::numeric_limits<std::size_t>::max() / 2);

    // phi(d) = m = 2 3^d - 1 - omega [l_* < d] (3^(d - l_*) - 1)/2 (theorem M2) for d <= MAX_RADIUS.
    [[nodiscard]] constexpr std::size_t ball_entries(std::size_t radius, std::optional<std::size_t> special_layer, int fixed_labels) noexcept
    {
        const bool inside = special_layer.has_value() && *special_layer < radius;
        return 2 * power_of_three(radius) - 1
            - (inside ? static_cast<std::size_t>(fixed_labels) * ((power_of_three(radius - *special_layer) - 1) / 2) : 0);
    }

    // The layers of the ball B_d around b0 != b^(0): their sizes (theorem M2), starts,
    // and the numbering of candidates and positions (lemma M11, section M8).
    class [[nodiscard]] ball_layout
    {
    private:
        std::size_t radius_;
        descent_result special_;
        // a_0, ..., a_{d+1}; the entries past a_{d+1} are unused.
        std::array<std::size_t, MAX_RADIUS + 2> starts_{};

    public:
        // From descent(b0, d); throws std::length_error for d > MAX_RADIUS.
        constexpr ball_layout(std::size_t radius, const descent_result& special);

        [[nodiscard]] constexpr std::size_t radius() const noexcept;
        // l_* when it is below d, empty otherwise.
        [[nodiscard]] constexpr std::optional<std::size_t> special_layer() const noexcept;
        // omega, the fixed labels of the special quadruple in layers 0..d-1; 0 without one.
        [[nodiscard]] constexpr int fixed_labels() const noexcept;
        // E_l: E for l = l_*, empty for the other layers (section M8).
        [[nodiscard]] constexpr std::span<const std::size_t> excluded(std::size_t layer) const& noexcept;
        std::span<const std::size_t> excluded(std::size_t layer) const&& = delete;
        // m = |B_d|.
        [[nodiscard]] constexpr std::size_t entries() const noexcept;
        // |L_l| for l <= d.
        [[nodiscard]] constexpr std::size_t layer_size(std::size_t layer) const noexcept;
        // a_l for l <= d + 1.
        [[nodiscard]] constexpr std::size_t layer_start(std::size_t layer) const noexcept;
        // h_l |L_l|, the candidates of layer l < d.
        [[nodiscard]] constexpr std::size_t candidates(std::size_t layer) const noexcept;
        // pi_l(g) = g - |{e in E_l : e < g}| (lemma M11).
        [[nodiscard]] constexpr std::size_t position(std::size_t layer, std::size_t candidate) const noexcept;
        // xi_l(q), the new candidate of layer l with position q (section M8).
        [[nodiscard]] constexpr std::size_t candidate(std::size_t layer, std::size_t position) const noexcept;

    private:
        // |L_k| = 4 3^(k-1) - omega 3^(k - l_* - 1) [k > l_*] for k >= 1 (proof of theorem M2).
        [[nodiscard]] constexpr std::size_t size_of_(std::size_t layer) const noexcept;
    };

    constexpr ball_layout::ball_layout(std::size_t radius, const descent_result& special)
        : radius_{radius}, special_{special}
    {
        if (radius > MAX_RADIUS)
            throw std::length_error{"the ball has more records than std::size_t counts"};
        const std::span<std::size_t> starts = std::span{starts_}.first(radius + 2);
        std::ranges::transform(std::views::iota(std::size_t{0}, radius + 1), starts.begin() + 1,
            [this](std::size_t layer) { return size_of_(layer); });
        std::partial_sum(starts.begin() + 1, starts.end(), starts.begin() + 1);
    }

    constexpr std::size_t ball_layout::radius() const noexcept { return radius_; }

    constexpr std::optional<std::size_t> ball_layout::special_layer() const noexcept { return special_.layer; }

    constexpr int ball_layout::fixed_labels() const noexcept { return special_.fixed_labels; }

    constexpr std::span<const std::size_t> ball_layout::excluded(std::size_t layer) const& noexcept
    {
        return special_.layer == layer ? special_.excluded.numbers() : std::span<const std::size_t>{};
    }

    constexpr std::size_t ball_layout::entries() const noexcept { return starts_[radius_ + 1]; }

    constexpr std::size_t ball_layout::layer_size(std::size_t layer) const noexcept
    {
        return starts_[layer + 1] - starts_[layer];
    }

    constexpr std::size_t ball_layout::layer_start(std::size_t layer) const noexcept { return starts_[layer]; }

    constexpr std::size_t ball_layout::candidates(std::size_t layer) const noexcept
    {
        return static_cast<std::size_t>(fanout(layer)) * layer_size(layer);
    }

    constexpr std::size_t ball_layout::position(std::size_t layer, std::size_t candidate) const noexcept
    {
        const std::span<const std::size_t> numbers = excluded(layer);
        return candidate - static_cast<std::size_t>(std::ranges::distance(numbers.begin(), std::ranges::lower_bound(numbers, candidate)));
    }

    constexpr std::size_t ball_layout::candidate(std::size_t layer, std::size_t position) const noexcept
    {
        return std::ranges::fold_left(excluded(layer), position, [](std::size_t number, std::size_t skipped) {
            return skipped <= number ? number + 1 : number;
        });
    }

    constexpr std::size_t ball_layout::size_of_(std::size_t layer) const noexcept
    {
        if (layer == 0)
            return 1;
        const bool past_special = special_.layer.has_value() && *special_.layer < layer;
        return 4 * power_of_three(layer - 1)
            - (past_special ? static_cast<std::size_t>(special_.fixed_labels) * power_of_three(layer - *special_.layer - 1) : 0);
    }

    // unrank(l, q) (section M8): the record N_{a_l + q}, built from b0 alone.
    template<int W>
    constexpr record<W> unrank(const ball_layout& layout, const quadruple<W>& b0, std::size_t layer, std::size_t position)
    {
        if (layer == 0)
            return root_record(b0);
        // Steps 2-5: the position k_t of the ancestor in each layer t < l and the local
        // number s_t of its candidate leading to the next ancestor.
        std::array<int, MAX_RADIUS> locals;
        const auto parent_of = [layout = std::cref(layout), locals = std::ref(locals)](std::size_t child, std::size_t t) {
            const std::size_t number = layout.get().candidate(t, child);
            const std::size_t children = static_cast<std::size_t>(fanout(t));
            locals.get()[t] = static_cast<int>(number % children);
            return number / children;
        };
        const std::size_t parent_position = parent_of(position, layer - 1);
        std::ranges::fold_right(std::views::iota(std::size_t{0}, layer - 1), parent_position,
            [parent_of = parent_of](std::size_t t, std::size_t child) { return parent_of(child, t); });
        // Steps 6-9: the reflections along the path from the root.
        quadruple<W> coordinates = b0;
        const int label = std::ranges::fold_left(std::span{locals}.first(layer), static_cast<int>(ROOT_LABEL),
            [coordinates = std::ref(coordinates)](int excluded, int local) {
                auto& c = coordinates.get();
                const int reflected = reflection_label(local, excluded);
                c[reflected] = reflected_coordinate(c, sum(c), reflected);
                return reflected;
            });
        return {coordinates, layer, layout.layer_start(layer - 1) + parent_position, static_cast<word>(label)};
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_LAYOUT_HPP
