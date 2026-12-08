#ifndef DESCARTES_ORBIT_BALL_FIXED_INTEGER_HPP
#define DESCARTES_ORBIT_BALL_FIXED_INTEGER_HPP

#include "descartes_orbit_ball/quadruple.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <cstdint>
#include <functional>
#include <ranges>
#include <tuple>

namespace descartes_orbit_ball
{
    // A 64-bit word of the representation in section M4; the width is the point.
    using word = std::uint64_t;

    inline constexpr int WORD_BITS = 64;

    // The widest coordinate the programs are compiled for, in words.
    inline constexpr int MAX_WORDS = 32;

    // The residue of an integer modulo 2^(64W) in W words, least significant first
    // (section M4). Read as two's complement it is the element of I_W, or -2^(64W-1).
    template<int W>
        requires (W >= 1)
    struct [[nodiscard]] fixed_integer
    {
        std::array<word, W> words;

        static constexpr fixed_integer of(long long value) noexcept;

        constexpr fixed_integer& operator+=(const fixed_integer& other) noexcept;
        constexpr fixed_integer& operator-=(const fixed_integer& other) noexcept;
        [[nodiscard]] constexpr bool negative() const noexcept;
        [[nodiscard]] constexpr bool operator==(const fixed_integer& other) const = default;
    };

    template<int W>
    constexpr fixed_integer<W> operator+(fixed_integer<W> left, const fixed_integer<W>& right) noexcept
    {
        left += right;
        return left;
    }

    template<int W>
    constexpr fixed_integer<W> operator-(fixed_integer<W> left, const fixed_integer<W>& right) noexcept
    {
        left -= right;
        return left;
    }

    template<int W>
    constexpr fixed_integer<W> operator-(const fixed_integer<W>& value) noexcept
    {
        return fixed_integer<W>{} - value;
    }

    // The order of the two's-complement values.
    template<int W>
    [[nodiscard]] constexpr std::strong_ordering operator<=>(
        const fixed_integer<W>& left, const fixed_integer<W>& right) noexcept
    {
        if (left.negative() != right.negative())
            return left.negative() ? std::strong_ordering::less : std::strong_ordering::greater;
        // Values of one sign compare as their unsigned words, most significant first.
        return std::lexicographical_compare_three_way(
            left.words.rbegin(), left.words.rend(), right.words.rbegin(), right.words.rend());
    }

    // The same value in W' >= W words.
    template<int Wider, int W>
        requires (Wider >= W)
    constexpr fixed_integer<Wider> widened(const fixed_integer<W>& value) noexcept
    {
        fixed_integer<Wider> result{};
        std::ranges::copy(value.words, result.words.begin());
        std::ranges::fill(result.words | std::views::drop(W), value.negative() ? ~word{0} : word{0});
        return result;
    }

    // The bit length of |z| for the value z the words hold, 0 for z = 0. The negation is taken
    // modulo 2^(64W) and read unsigned, so the magnitude of -2^(64W-1) is 2^(64W-1).
    template<int W>
    [[nodiscard]] constexpr int magnitude_bits(const fixed_integer<W>& value) noexcept
    {
        const fixed_integer<W> magnitude = value.negative() ? -value : value;
        const std::ranges::subrange highest = std::ranges::find_last_if(magnitude.words, [](word digit) { return digit != 0; });
        if (highest.empty())
            return 0;
        return static_cast<int>(highest.begin() - magnitude.words.begin()) * WORD_BITS + std::bit_width(highest.front());
    }

    // A quadruple of coordinates in W words. Its sigma and reflections (quadruple.hpp)
    // are computed modulo 2^(64W): a coordinate of R_j(b) is exact whenever it lies in
    // I_W (lemma M6), however large sigma(b) is.
    template<int W>
    using quadruple = quadruple_of<fixed_integer<W>>;

    // The sign of sigma(b) for coordinates in I_W: -1, 0 or 1. The sum is taken in
    // W + 1 words, where it cannot wrap.
    template<int W>
    [[nodiscard]] constexpr int sum_sign(const quadruple<W>& b) noexcept
    {
        const fixed_integer<W + 1> total = std::ranges::fold_left(
            b | std::views::transform(widened<W + 1, W>), fixed_integer<W + 1>{}, std::plus<>{});
        if (total == fixed_integer<W + 1>{})
            return 0;
        return total.negative() ? -1 : 1;
    }

    template<int W>
        requires (W >= 1)
    constexpr fixed_integer<W> fixed_integer<W>::of(long long value) noexcept
    {
        fixed_integer result{};
        result.words.front() = static_cast<word>(value);
        std::ranges::fill(result.words | std::views::drop(1), value < 0 ? ~word{0} : word{0});
        return result;
    }

    // Both operations are carry chains, word by word: for_each applies its function in order.
    template<int W>
        requires (W >= 1)
    constexpr fixed_integer<W>& fixed_integer<W>::operator+=(const fixed_integer& other) noexcept
    {
        std::ranges::for_each(std::views::zip(words, other.words),
            [carry = word{0}](std::tuple<word&, const word&> digits) mutable {
                auto [total, addend] = digits;
                const word partial = total + addend;
                const word carried = partial + carry;
                carry = static_cast<word>(partial < addend) + static_cast<word>(carried < partial);
                total = carried;
            });
        return *this;
    }

    template<int W>
        requires (W >= 1)
    constexpr fixed_integer<W>& fixed_integer<W>::operator-=(const fixed_integer& other) noexcept
    {
        std::ranges::for_each(std::views::zip(words, other.words),
            [borrow = word{0}](std::tuple<word&, const word&> digits) mutable {
                auto [difference, subtrahend] = digits;
                const word partial = difference - subtrahend;
                const word borrowed = partial - borrow;
                borrow = static_cast<word>(difference < subtrahend) + static_cast<word>(partial < borrow);
                difference = borrowed;
            });
        return *this;
    }

    template<int W>
        requires (W >= 1)
    constexpr bool fixed_integer<W>::negative() const noexcept
    {
        return (words.back() >> (WORD_BITS - 1)) != 0;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_FIXED_INTEGER_HPP
