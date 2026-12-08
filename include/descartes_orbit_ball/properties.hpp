#ifndef DESCARTES_ORBIT_BALL_PROPERTIES_HPP
#define DESCARTES_ORBIT_BALL_PROPERTIES_HPP

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/generation.hpp"
#include "descartes_orbit_ball/input_check.hpp"
#include "descartes_orbit_ball/layout.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>

// Inputs with prescribed properties (section 3 of test_generation); the width W is chosen
// by lemma 9 in width.hpp.
namespace descartes_orbit_ball
{
    // The smallest d with phi(d) >= phi_* (lemma 10(c) of test_generation). The zero orbit
    // has one record at every radius. Throws std::length_error when no supported d reaches phi_*.
    [[nodiscard]] inline std::size_t radius_for_entries(const exact_quadruple& b0, std::size_t target)
    {
        if (is_zero(b0))
        {
            if (target > 1)
                throw std::length_error{"the zero orbit has one record at every radius"};
            return 0;
        }
        const reduction reduced = reduce(b0);
        const int fixed_labels = static_cast<int>(reduced.fixed.count());
        const std::optional<std::size_t> special_layer =
            fixed_labels == 0 ? std::nullopt : std::optional<std::size_t>{reduced.steps};
        const std::ranges::iota_view<std::size_t, std::size_t> radii{0, MAX_RADIUS + 1};
        const std::input_iterator auto found = std::ranges::partition_point(radii,
            [special_layer = special_layer, fixed_labels = fixed_labels, target = target](std::size_t radius) {
                return ball_entries(radius, special_layer, fixed_labels) < target;
            });
        if (found == radii.end())
            throw std::length_error{"no radius up to MAX_RADIUS gives that many records"};
        return *found;
    }

    // The control root of lemma 11 of test_generation with omega fixed labels: (0,0,1,1) for 2,
    // (-1,2,2,3) for 1 and (-3,5,8,8) for 0; throws std::invalid_argument for another omega.
    [[nodiscard]] inline exact_quadruple control_root(int fixed_labels)
    {
        switch (fixed_labels)
        {
        case 2:
            return {0, 0, 1, 1};
        case 1:
            return {-1, 2, 2, 3};
        case 0:
            return {-3, 5, 8, 8};
        default:
            throw std::invalid_argument{"a control root has 2, 1 or 0 fixed labels"};
        }
    }

    // A control input k walk(v^pi, t) (lemma 11(d) of test_generation).
    template<std::uniform_random_bit_generator Engine>
    [[nodiscard]] exact_quadruple control_input(const exact_quadruple& root, const permutation& arrangement,
        std::size_t steps, const big_integer& scale, Engine& engine)
    {
        return scaled(walk(permuted(root, arrangement), steps, engine), scale);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_PROPERTIES_HPP
