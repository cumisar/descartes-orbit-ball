#ifndef DESCARTES_ORBIT_BALL_INPUT_CHECK_HPP
#define DESCARTES_ORBIT_BALL_INPUT_CHECK_HPP

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/generation.hpp"
#include "descartes_orbit_ball/quadruple.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>

// The input check of section 4 of test_generation.
namespace descartes_orbit_ball
{
    // reduce(b): the reduced quadruple of the orbit, the descent's length and its fixed labels.
    struct [[nodiscard]] reduction
    {
        exact_quadruple reduced;
        std::size_t steps;
        std::bitset<LABELS> fixed;
    };

    // reduce(b) (lemma 12 of test_generation) for a nonzero Descartes quadruple b: the descent
    // to the end, the one decreasing reflection at a time (lemma M9(c)).
    inline reduction reduce(const exact_quadruple& b)
    {
        constexpr std::ranges::iota_view<int, int> labels{0, LABELS};
        reduction result{b, 0, {}};
        // The listing's loop: one step of the descent per pass.
        while (true)
        {
            exact_quadruple& current = result.reduced;
            const big_integer sigma = sum(current);
            std::array<big_integer, LABELS> images;
            std::ranges::transform(labels, images.begin(), [current = std::cref(current), sigma = std::cref(sigma)](int j) {
                return reflected_coordinate(current.get(), sigma.get(), j);
            });
            // sigma(R_j c) = sigma - c_j + (R_j c)_j.
            const std::input_iterator auto decreasing = std::ranges::find_if(labels,
                [images = std::cref(images), current = std::cref(current), size = abs(sigma), sigma = std::cref(sigma)](int j) {
                    return abs(sigma.get() - current.get()[j] + images.get()[j]) < size;
                });
            if (decreasing == labels.end())
            {
                std::ranges::for_each(labels, [fixed = std::ref(result.fixed), images = std::cref(images), current = std::cref(current)](int j) {
                    fixed.get()[static_cast<std::size_t>(j)] = images.get()[j] == current.get()[j];
                });
                return result;
            }
            current[*decreasing] = images[*decreasing];
            ++result.steps;
        }
    }

    // Which step of check_input refused the input (theorem 5 of test_generation).
    enum class [[nodiscard]] input_verdict
    {
        ACCEPTED,
        // Step 1: K, Omega, t' or k is outside the condition of theorem 4.
        INVALID_PARAMETERS,
        // Step 2: b0 is not a nonzero Descartes quadruple.
        NOT_DESCARTES,
        // Step 4: gcd or sign of the reduced quadruple disagrees with k.
        WRONG_SCALE,
        // Step 5: the arranged root is not v, or v_0 is outside -K..-1.
        WRONG_ROOT,
        // Step 6: the descent length or the fixed labels disagree.
        WRONG_WALK,
    };

    // check_input(b0, K, Omega, t', k, v, omega') (theorem 5 of test_generation): accepts exactly
    // when generate(K, Omega, t', k) can return b0 after choosing v with omega' fixed labels.
    inline input_verdict check_input(const exact_quadruple& b0, long long bound, std::span<const int> fixed_label_counts,
        long long steps, const big_integer& scale, const exact_quadruple& root, int root_fixed_labels)
    {
        if (!valid_generation(bound, fixed_label_counts, steps, scale))
            return input_verdict::INVALID_PARAMETERS;
        if (is_zero(b0) || form(b0).sign() != 0)
            return input_verdict::NOT_DESCARTES;
        const reduction reduced = reduce(b0);
        if (gcd(reduced.reduced) != abs(scale) || scale.sign() != sum(reduced.reduced).sign())
            return input_verdict::WRONG_SCALE;
        if (ascending(divided(reduced.reduced, scale)) != root || root[0] < -bound || root[0] > -1)
            return input_verdict::WRONG_ROOT;
        if (reduced.steps != static_cast<std::size_t>(steps) || static_cast<int>(reduced.fixed.count()) != root_fixed_labels
            || !std::ranges::contains(fixed_label_counts, root_fixed_labels))
            return input_verdict::WRONG_WALK;
        return input_verdict::ACCEPTED;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_INPUT_CHECK_HPP
