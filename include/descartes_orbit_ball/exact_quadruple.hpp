#ifndef DESCARTES_ORBIT_BALL_EXACT_QUADRUPLE_HPP
#define DESCARTES_ORBIT_BALL_EXACT_QUADRUPLE_HPP

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/quadruple.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <tuple>

namespace descartes_orbit_ball
{
    // A quadruple of integers of any size.
    using exact_quadruple = quadruple_of<big_integer>;

    // A permutation pi of the labels 0..3: the bijection i -> pi[i] (lemma 3 of test_generation).
    using permutation = std::array<int, LABELS>;

    // Q(b) = 2 sum b_i^2 - sigma(b)^2; b is a Descartes quadruple when Q(b) = 0 (section M1).
    inline big_integer form(const exact_quadruple& b)
    {
        const big_integer squares = std::ranges::fold_left(
            b | std::views::transform([](const big_integer& value) { return value * value; }), big_integer{}, std::plus<>{});
        const big_integer sigma = sum(b);
        return squares + squares - sigma * sigma;
    }

    [[nodiscard]] inline bool is_zero(const exact_quadruple& b)
    {
        return std::ranges::all_of(b, [](const big_integer& value) { return value.sign() == 0; });
    }

    // gcd(b) for b != b^(0).
    inline big_integer gcd(const exact_quadruple& b)
    {
        return std::ranges::fold_left(b, big_integer{}, [](const big_integer& left, const big_integer& right) {
            return gcd(left, right);
        });
    }

    // k b.
    [[nodiscard]] inline exact_quadruple scaled(exact_quadruple b, const big_integer& k)
    {
        std::ranges::for_each(b, [k = std::cref(k)](big_integer& value) { value *= k.get(); });
        return b;
    }

    // b / k for a k dividing every coordinate.
    [[nodiscard]] inline exact_quadruple divided(exact_quadruple b, const big_integer& k)
    {
        std::ranges::for_each(b, [k = std::cref(k)](big_integer& value) { value /= k.get(); });
        return b;
    }

    // b^pi: (b^pi)_{pi(i)} = b_i.
    [[nodiscard]] inline exact_quadruple permuted(const exact_quadruple& b, const permutation& pi)
    {
        exact_quadruple result;
        std::ranges::for_each(std::views::zip(pi, b),
            [result = std::ref(result)](std::tuple<const int&, const big_integer&> moved) {
                const auto [target, value] = moved;
                result.get()[target] = value;
            });
        return result;
    }

    // b^up, the coordinates in ascending order (lemma 5 of test_generation).
    [[nodiscard]] inline exact_quadruple ascending(exact_quadruple b)
    {
        std::ranges::sort(b);
        return b;
    }

    // enc_W(z) for z in I_W (section M4); empty when |z| >= 2^(64W-1).
    template<int W>
    [[nodiscard]] std::optional<fixed_integer<W>> encoded(const big_integer& z)
    {
        if (z.bit_width() > static_cast<std::size_t>(WORD_BITS * W - 1))
            return std::nullopt;
        fixed_integer<W> magnitude{};
        std::ranges::transform(std::views::iota(std::size_t{0}, magnitude.words.size()), magnitude.words.begin(),
            [z = std::cref(z)](std::size_t index) { return z.get().magnitude_word(index); });
        return z.sign() < 0 ? -magnitude : magnitude;
    }

    // The two's-complement value of the words.
    template<int W>
    big_integer decoded(const fixed_integer<W>& z)
    {
        const fixed_integer<W> magnitude = z.negative() ? -z : z;
        return big_integer::from_words(magnitude.words, z.negative());
    }

    // The coordinates in W words, when all lie in I_W.
    template<int W>
    [[nodiscard]] std::optional<quadruple<W>> encoded(const exact_quadruple& b)
    {
        const std::array<std::optional<fixed_integer<W>>, LABELS> coordinates{
            encoded<W>(b[0]), encoded<W>(b[1]), encoded<W>(b[2]), encoded<W>(b[3])};
        if (!std::ranges::all_of(coordinates, &std::optional<fixed_integer<W>>::has_value))
            return std::nullopt;
        quadruple<W> result;
        std::ranges::transform(coordinates, result.begin(), [](const std::optional<fixed_integer<W>>& value) {
            return *value;
        });
        return result;
    }

    template<int W>
    [[nodiscard]] exact_quadruple decoded(const quadruple<W>& b)
    {
        exact_quadruple result;
        std::ranges::transform(b, result.begin(), [](const fixed_integer<W>& value) { return decoded(value); });
        return result;
    }

    // The least W with every coordinate in I_W (theorem 8(c) of test_generation).
    [[nodiscard]] inline int words_of(const exact_quadruple& b)
    {
        const std::size_t widest = std::ranges::max(b | std::views::transform(&big_integer::bit_width));
        return static_cast<int>(widest / WORD_BITS + 1);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_EXACT_QUADRUPLE_HPP
