#ifndef DESCARTES_ORBIT_BALL_WIDTH_HPP
#define DESCARTES_ORBIT_BALL_WIDTH_HPP

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <ranges>
#include <stdexcept>

namespace descartes_orbit_ball
{
    namespace detail
    {
        // theta_t and zeta_t with gamma^t = theta_t + zeta_t sqrt 2 (lemma 9(c) of test_generation).
        struct gamma_power
        {
            big_integer theta;
            big_integer zeta;
        };

        inline gamma_power gamma_to(std::size_t exponent)
        {
            return std::ranges::fold_left(std::views::iota(std::size_t{0}, exponent), gamma_power{1, 0},
                [](const gamma_power& power, std::size_t) -> gamma_power {
                    return {3 * power.theta + 4 * power.zeta, 2 * power.theta + 3 * power.zeta};
                });
        }
    } // namespace detail

    // eta = floor(log2 X) for X = gamma^d |sigma(b0)| / sqrt 2, by the integer comparisons
    // of lemma 9(c) of test_generation; b0 != b^(0) is a Descartes quadruple.
    [[nodiscard]] inline long long magnitude_exponent(const exact_quadruple& b0, std::size_t radius)
    {
        const detail::gamma_power power = detail::gamma_to(2 * radius);
        const big_integer sigma = sum(b0);
        const big_integer squared = sigma * sigma;
        const big_integer rational_part = squared * power.theta;
        const big_integer irrational_square = 2 * squared * squared * power.zeta * power.zeta;
        // 2^f <= X for f >= 0, which holds exactly for f <= eta.
        const std::predicate<std::size_t> auto at_most_x = [rational = std::cref(rational_part),
                                                               irrational = std::cref(irrational_square)](std::size_t f) {
            const big_integer bound = big_integer{1} << (2 * f + 1);
            if (bound <= rational.get())
                return true;
            const big_integer excess = bound - rational.get();
            return excess * excess <= irrational.get();
        };
        // 2^(2f+1) <= 2 X^2 < sigma^2 (theta + 2 zeta) fails once 2f + 1 reaches its bit width.
        const std::size_t limit = (squared * (power.theta + 2 * power.zeta)).bit_width() / 2 + 1;
        const std::ranges::iota_view<std::size_t, std::size_t> exponents{0, limit};
        return static_cast<long long>(*std::ranges::partition_point(exponents, at_most_x)) - 1;
    }

    // W(b0, d) (lemma M7) for a Descartes quadruple b0; 1 for b0 = b^(0), whose ball is its root.
    [[nodiscard]] inline int required_words(const exact_quadruple& b0, std::size_t radius)
    {
        if (is_zero(b0))
            return 1;
        return static_cast<int>((magnitude_exponent(b0, radius) + 2 + WORD_BITS - 1) / WORD_BITS);
    }

    // The largest s with W(2^s b0, d) = W* for nonzero b0 and W* >= W(b0, d) (lemma 9(b) of test_generation).
    [[nodiscard]] inline std::size_t scale_exponent(const exact_quadruple& b0, std::size_t radius, int target_words)
    {
        if (is_zero(b0))
            throw std::invalid_argument{"no largest scaling exponent for the zero orbit"};
        if (target_words < required_words(b0, radius))
            throw std::invalid_argument{"the target width is below W(b0, d)"};
        return static_cast<std::size_t>(static_cast<long long>(WORD_BITS) * target_words - 2 - magnitude_exponent(b0, radius));
    }

    namespace detail
    {
        // Compares the run-time width with each W in turn and calls the matching instantiation directly.
        template<typename Result, int W, typename Action>
        Result dispatch_width(int words, Action& action)
        {
            if constexpr (W < MAX_WORDS)
            {
                if (words != W)
                    return dispatch_width<Result, W + 1>(words, action);
            }
            return action.template operator()<W>();
        }
    } // namespace detail

    // Calls action.template operator()<W>() for the run-time width W in 1..MAX_WORDS; every
    // instantiation returns the same type.
    template<typename Action>
    decltype(auto) with_width(int words, Action&& action)
    {
        if (words < 1 || words > MAX_WORDS)
            throw std::out_of_range{"the coordinate width exceeds the compiled MAX_WORDS"};
        using result = decltype(action.template operator()<1>());
        return detail::dispatch_width<result, 1>(words, action);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_WIDTH_HPP
