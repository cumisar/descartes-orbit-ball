#ifndef DESCARTES_ORBIT_BALL_BIG_INTEGER_HPP
#define DESCARTES_ORBIT_BALL_BIG_INTEGER_HPP

#include "macos_compat.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace descartes_orbit_ball
{
    // An integer of any size, for the work around the programs: reading inputs,
    // generating them, checking them and choosing the width W. Multiplication,
    // division and gcd are the schoolbook algorithms of [Knuth, 4.3.1, 4.5.2].
    class [[nodiscard]] big_integer
    {
    public:
        struct division;
    private:
        // Base-2^32 digits: the product of two fits in a word.
        using limb = std::uint32_t;

        static constexpr int LIMB_BITS = 32;
        static constexpr word BASE = word{1} << LIMB_BITS;

        // Least significant first, without leading zero limbs; empty for zero.
        std::vector<limb> magnitude_;
        // Never set for zero.
        bool negative_ = false;

    public:
        constexpr big_integer() noexcept = default;
        constexpr big_integer(const big_integer&) = default;
        constexpr big_integer& operator=(const big_integer&) = default;
        constexpr big_integer(big_integer&& other) noexcept
            : magnitude_{std::move(other.magnitude_)}, negative_{std::exchange(other.negative_, false)}
        {
            other.magnitude_.clear();
        }

        constexpr big_integer& operator=(big_integer&& other) noexcept
        {
            if (this != &other)
            {
                magnitude_ = std::move(other.magnitude_);
                negative_ = std::exchange(other.negative_, false);
                other.magnitude_.clear();
            }
            return *this;
        }

        constexpr big_integer(long long value);
        // Decimal digits with an optional sign; throws std::invalid_argument otherwise.
        constexpr explicit big_integer(std::string_view decimal);

        // The integer with the given 64-bit magnitude words, least significant first.
        static constexpr big_integer from_words(std::span<const word> magnitude, bool negative);
        // The quotient truncated toward zero and the remainder with the dividend's sign;
        // throws std::domain_error on a zero divisor.
        static constexpr division divide(const big_integer& dividend, const big_integer& divisor);

        [[nodiscard]] constexpr std::string to_string() const;
        [[nodiscard]] constexpr int sign() const noexcept;
        // The number of bits of |value|; 0 for zero.
        [[nodiscard]] constexpr std::size_t bit_width() const noexcept;
        // The 64-bit word `index` of |value|, least significant first.
        [[nodiscard]] constexpr word magnitude_word(std::size_t index) const noexcept;

        constexpr big_integer& operator+=(const big_integer& other);
        constexpr big_integer& operator-=(const big_integer& other);
        constexpr big_integer& operator*=(const big_integer& other);
        constexpr big_integer& operator/=(const big_integer& other);
        constexpr big_integer& operator%=(const big_integer& other);
        constexpr big_integer& operator<<=(std::size_t bits);
        [[nodiscard]] constexpr bool operator==(const big_integer& other) const = default;

        friend constexpr std::strong_ordering operator<=>(const big_integer& left, const big_integer& right) noexcept;
        friend constexpr big_integer operator-(big_integer value) noexcept;

    private:
        constexpr void trim_() noexcept;
        // magnitude = 10^|digits| magnitude + digits, for at most nine digits.
        constexpr void accumulate_decimal_(std::string_view digits);
        constexpr limb divide_small_(limb divisor) noexcept;

        [[nodiscard]] static constexpr std::strong_ordering compare_magnitudes_(
            std::span<const limb> left, std::span<const limb> right) noexcept;
        // target += addend, the carry running on through target; returns the carry out.
        static constexpr word add_into_(std::span<limb> target, std::span<const limb> addend) noexcept;
        // target -= subtrahend, the borrow running on through target; returns the borrow out.
        static constexpr word subtract_from_(std::span<limb> target, std::span<const limb> subtrahend) noexcept;
        // target += multiplier * factor over the length of factor; returns the carry out.
        static constexpr word multiply_add_(std::span<limb> target, std::span<const limb> factor, word multiplier) noexcept;
        // Shifts by 0 < shift < 32 bits; returns the bits shifted out.
        static constexpr limb shift_left_(std::span<limb> digits, int shift) noexcept;
        static constexpr void shift_right_(std::span<limb> digits, int shift) noexcept;
        // target = minuend - target for minuend >= target, target widened to the minuend's length.
        static constexpr void subtract_reversed_(std::vector<limb>& target, std::span<const limb> minuend);
        // target -= digit * divisor over divisor's length and the one limb above it;
        // returns true when the difference went below zero.
        [[nodiscard]] static constexpr bool multiply_subtract_(std::span<limb> target, std::span<const limb> divisor, word digit) noexcept;
        // *this += (-1)^negative * magnitude, in place.
        constexpr void add_signed_(std::span<const limb> magnitude, bool negative);
        [[nodiscard]] static constexpr std::vector<limb> multiply_magnitudes_(
            std::span<const limb> left, std::span<const limb> right);
        // Knuth's algorithm D; requires a nonzero divisor.
        [[nodiscard]] static constexpr std::pair<std::vector<limb>, std::vector<limb>> divide_magnitudes_(
            std::span<const limb> dividend, std::span<const limb> divisor);
        // Steps D3-D6 for one quotient digit: window holds the n + 1 current dividend digits
        // and becomes the remainder; returns the digit.
        [[nodiscard]] static constexpr limb divide_window_(std::span<limb> window, std::span<const limb> divisor) noexcept;
        [[nodiscard]] static constexpr std::vector<limb> trimmed_(std::vector<limb> digits) noexcept;
    };

    struct big_integer::division
    {
        big_integer quotient;
        big_integer remainder;
    };

    constexpr big_integer operator+(big_integer left, const big_integer& right)
    {
        left += right;
        return left;
    }

    constexpr big_integer operator-(big_integer left, const big_integer& right)
    {
        left -= right;
        return left;
    }

    constexpr big_integer operator*(big_integer left, const big_integer& right)
    {
        left *= right;
        return left;
    }

    constexpr big_integer operator/(big_integer left, const big_integer& right)
    {
        left /= right;
        return left;
    }

    constexpr big_integer operator%(big_integer left, const big_integer& right)
    {
        left %= right;
        return left;
    }

    constexpr big_integer operator<<(big_integer value, std::size_t bits)
    {
        value <<= bits;
        return value;
    }

    constexpr big_integer operator-(big_integer value) noexcept
    {
        value.negative_ = !value.negative_ && !value.magnitude_.empty();
        return value;
    }

    constexpr big_integer abs(big_integer value) noexcept
    {
        return value.sign() < 0 ? -std::move(value) : std::move(value);
    }

    // The nonnegative greatest common divisor, by Euclid's algorithm; gcd(0, 0) = 0.
    constexpr big_integer gcd(const big_integer& left, const big_integer& right)
    {
        if (right.sign() == 0)
            return abs(left);
        big_integer a = left;
        big_integer b = right;
        // The remainder has smaller magnitude, and only the current pair is retained.
        while (b.sign() != 0)
        {
            big_integer remainder = big_integer::divide(a, b).remainder;
            a = std::move(b);
            b = std::move(remainder);
        }
        return abs(std::move(a));
    }

    // base^exponent by repeated squaring.
    constexpr big_integer power(const big_integer& base, unsigned exponent)
    {
        if (exponent == 0)
            return 1;
        if (exponent == 1)
            return base;
        big_integer result = power(base * base, exponent / 2);
        if (exponent % 2 != 0)
            result *= base;
        return result;
    }

    constexpr std::strong_ordering operator<=>(const big_integer& left, const big_integer& right) noexcept
    {
        if (left.negative_ != right.negative_)
            return left.negative_ ? std::strong_ordering::less : std::strong_ordering::greater;
        const std::strong_ordering magnitudes = big_integer::compare_magnitudes_(left.magnitude_, right.magnitude_);
        return left.negative_ ? 0 <=> magnitudes : magnitudes;
    }

    constexpr big_integer::big_integer(long long value)
        : magnitude_{}, negative_{value < 0}
    {
        const word magnitude = value < 0 ? word{0} - static_cast<word>(value) : static_cast<word>(value);
        magnitude_ = trimmed_({static_cast<limb>(magnitude), static_cast<limb>(magnitude >> LIMB_BITS)});
    }

    constexpr big_integer::big_integer(std::string_view decimal)
    {
        const bool negative = decimal.starts_with('-');
        if (negative || decimal.starts_with('+'))
            decimal.remove_prefix(1);
        if (decimal.empty() || !std::ranges::all_of(decimal, [](char digit) { return digit >= '0' && digit <= '9'; }))
            throw std::invalid_argument{"expected a decimal integer"};
        // Nine decimal digits fit a limb: the leading group, then groups of nine.
        constexpr std::size_t GROUP = 9;
        const std::size_t head = (decimal.size() - 1) % GROUP + 1;
        accumulate_decimal_(decimal.substr(0, head));
        for (std::size_t offset = head; offset < decimal.size(); offset += GROUP)
            accumulate_decimal_(decimal.substr(offset, GROUP));
        negative_ = negative && !magnitude_.empty();
    }

    constexpr big_integer big_integer::from_words(std::span<const word> magnitude, bool negative)
    {
        big_integer result;
        result.magnitude_ = trimmed_(magnitude
            | std::views::transform([](word value) {
                  return std::array{static_cast<limb>(value), static_cast<limb>(value >> LIMB_BITS)};
              })
            | std::views::join | std::ranges::to<std::vector>());
        result.negative_ = negative && !result.magnitude_.empty();
        return result;
    }

    constexpr big_integer::division big_integer::divide(const big_integer& dividend, const big_integer& divisor)
    {
        if (divisor.magnitude_.empty())
            throw std::domain_error{"division by zero"};
        auto [quotient, remainder] = divide_magnitudes_(dividend.magnitude_, divisor.magnitude_);
        division result;
        result.quotient.magnitude_ = std::move(quotient);
        result.quotient.negative_ = dividend.negative_ != divisor.negative_ && !result.quotient.magnitude_.empty();
        result.remainder.magnitude_ = std::move(remainder);
        result.remainder.negative_ = dividend.negative_ && !result.remainder.magnitude_.empty();
        return result;
    }

    constexpr std::string big_integer::to_string() const
    {
        constexpr limb GROUP_SCALE = 1'000'000'000;
        constexpr std::size_t GROUP = 9;
        // A group of nine digits takes log2(10^9) > 29 bits off the magnitude.
        big_integer remaining = abs(*this);
        std::vector<limb> groups;
        std::ranges::generate_n(std::back_inserter(groups), static_cast<std::ptrdiff_t>(bit_width() / 29 + 1),
            [remaining = std::ref(remaining)] { return remaining.get().divide_small_(GROUP_SCALE); });
        groups = trimmed_(std::move(groups));
        const std::invocable<limb> auto digits = [](limb group) {
            std::array<char, GROUP> text{};
            const std::to_chars_result written = std::to_chars(text.data(), text.data() + text.size(), group);
            return std::string{std::string_view{text.data(), written.ptr}};
        };
        if (groups.empty())
            return "0";
        return std::ranges::fold_left(groups | std::views::reverse | std::views::drop(1),
            (negative_ ? "-" : "") + digits(groups.back()), [digits = digits](std::string text, limb group) {
                const std::string next = digits(group);
                return std::move(text) + std::string(GROUP - next.size(), '0') + next;
            });
    }

    constexpr int big_integer::sign() const noexcept
    {
        if (magnitude_.empty())
            return 0;
        return negative_ ? -1 : 1;
    }

    constexpr std::size_t big_integer::bit_width() const noexcept
    {
        if (magnitude_.empty())
            return 0;
        return (magnitude_.size() - 1) * LIMB_BITS + static_cast<std::size_t>(std::bit_width(magnitude_.back()));
    }

    constexpr word big_integer::magnitude_word(std::size_t index) const noexcept
    {
        if (magnitude_.empty() || index > (magnitude_.size() - 1) / 2)
            return 0;
        const std::size_t low = 2 * index;
        const word high = low + 1 < magnitude_.size() ? magnitude_[low + 1] : 0;
        return magnitude_[low] | high << LIMB_BITS;
    }

    constexpr big_integer& big_integer::operator+=(const big_integer& other)
    {
        add_signed_(other.magnitude_, other.negative_);
        return *this;
    }

    constexpr big_integer& big_integer::operator-=(const big_integer& other)
    {
        add_signed_(other.magnitude_, !other.negative_);
        return *this;
    }

    constexpr big_integer& big_integer::operator*=(const big_integer& other)
    {
        magnitude_ = multiply_magnitudes_(magnitude_, other.magnitude_);
        negative_ = negative_ != other.negative_ && !magnitude_.empty();
        return *this;
    }

    constexpr big_integer& big_integer::operator/=(const big_integer& other)
    {
        *this = divide(*this, other).quotient;
        return *this;
    }

    constexpr big_integer& big_integer::operator%=(const big_integer& other)
    {
        *this = divide(*this, other).remainder;
        return *this;
    }

    constexpr big_integer& big_integer::operator<<=(std::size_t bits)
    {
        if (magnitude_.empty() || bits == 0)
            return *this;
        const std::size_t words = bits / LIMB_BITS;
        const int shift = static_cast<int>(bits % LIMB_BITS);
        const bool carry = shift != 0 && (magnitude_.back() >> (LIMB_BITS - shift)) != 0;
        const std::size_t digits = magnitude_.size();
        const std::size_t added = words + carry;
        if (added > magnitude_.max_size() - digits)
            throw std::length_error{"integer shift exceeds the maximum magnitude size"};
        magnitude_.resize(digits + added);
        const auto shifted = std::span{magnitude_}.subspan(words, digits);
        if (words != 0)
        {
            std::ranges::move_backward(std::span{magnitude_}.first(digits), shifted.end());
            std::ranges::fill(std::span{magnitude_}.first(words), limb{0});
        }
        if (shift != 0)
        {
            const limb overflow = shift_left_(shifted, shift);
            if (carry)
                magnitude_.back() = overflow;
        }
        return *this;
    }

    constexpr void big_integer::trim_() noexcept
    {
        magnitude_ = trimmed_(std::move(magnitude_));
    }

    constexpr void big_integer::accumulate_decimal_(std::string_view digits)
    {
        constexpr std::array<limb, 10> POWERS_OF_TEN{1, 10, 100, 1'000, 10'000, 100'000, 1'000'000, 10'000'000,
            100'000'000, 1'000'000'000};
        const limb value = std::ranges::fold_left(digits, limb{0}, [](limb total, char digit) {
            return total * 10 + static_cast<limb>(digit - '0');
        });
        // The digits' value enters as the carry into the lowest limb.
        const word carry = std::ranges::fold_left(magnitude_, word{value},
            [scale = word{POWERS_OF_TEN[digits.size()]}](word carried, limb& digit) {
                const word sum = word{digit} * scale + carried;
                digit = static_cast<limb>(sum);
                return sum >> LIMB_BITS;
            });
        if (carry != 0)
            magnitude_.push_back(static_cast<limb>(carry));
    }

    constexpr big_integer::limb big_integer::divide_small_(limb divisor) noexcept
    {
        const word remainder = std::ranges::fold_left(magnitude_ | std::views::reverse, word{0},
            [divisor = divisor](word carried, limb& digit) {
                const word current = carried << LIMB_BITS | digit;
                digit = static_cast<limb>(current / divisor);
                return current % divisor;
            });
        trim_();
        return static_cast<limb>(remainder);
    }

    constexpr std::strong_ordering big_integer::compare_magnitudes_(
        std::span<const limb> left, std::span<const limb> right) noexcept
    {
        if (left.size() != right.size())
            return left.size() <=> right.size();
        return std::lexicographical_compare_three_way(left.rbegin(), left.rend(), right.rbegin(), right.rend());
    }

    constexpr word big_integer::add_into_(std::span<limb> target, std::span<const limb> addend) noexcept
    {
        const word carry = std::ranges::fold_left(std::views::zip(target, addend), word{0},
            [](word carried, std::tuple<limb&, const limb&> digits) {
                auto [total, digit] = digits;
                const word sum = word{total} + digit + carried;
                total = static_cast<limb>(sum);
                return sum >> LIMB_BITS;
            });
        return std::ranges::fold_left(target | std::views::drop(addend.size()), carry, [](word carried, limb& total) {
            const word sum = word{total} + carried;
            total = static_cast<limb>(sum);
            return sum >> LIMB_BITS;
        });
    }

    constexpr word big_integer::subtract_from_(std::span<limb> target, std::span<const limb> subtrahend) noexcept
    {
        // A difference of limbs minus a borrow wraps below zero exactly when bit 32 is set.
        const word borrow = std::ranges::fold_left(std::views::zip(target, subtrahend), word{0},
            [](word borrowed, std::tuple<limb&, const limb&> digits) {
                auto [difference, digit] = digits;
                const word result = word{difference} - digit - borrowed;
                difference = static_cast<limb>(result);
                return (result >> LIMB_BITS) & 1;
            });
        return std::ranges::fold_left(target | std::views::drop(subtrahend.size()), borrow, [](word borrowed, limb& difference) {
            const word result = word{difference} - borrowed;
            difference = static_cast<limb>(result);
            return (result >> LIMB_BITS) & 1;
        });
    }

    constexpr word big_integer::multiply_add_(std::span<limb> target, std::span<const limb> factor, word multiplier) noexcept
    {
        // (2^32 - 1)^2 + 2 (2^32 - 1) < 2^64: a product with two limbs added fits a word.
        return std::ranges::fold_left(std::views::zip(target, factor), word{0},
            [multiplier = multiplier](word carried, std::tuple<limb&, const limb&> digits) {
                auto [total, digit] = digits;
                const word sum = multiplier * digit + total + carried;
                total = static_cast<limb>(sum);
                return sum >> LIMB_BITS;
            });
    }

    constexpr big_integer::limb big_integer::shift_left_(std::span<limb> digits, int shift) noexcept
    {
        return std::ranges::fold_left(digits, limb{0}, [shift = shift](limb carried, limb& digit) {
            const limb next = digit >> (LIMB_BITS - shift);
            digit = static_cast<limb>(digit << shift) | carried;
            return next;
        });
    }

    constexpr void big_integer::shift_right_(std::span<limb> digits, int shift) noexcept
    {
        std::ranges::for_each(digits | std::views::reverse, [carried = limb{0}, shift = shift](limb& digit) mutable {
            const limb next = static_cast<limb>(digit << (LIMB_BITS - shift));
            digit = (digit >> shift) | carried;
            carried = next;
        });
    }

    constexpr void big_integer::subtract_reversed_(std::vector<limb>& target, std::span<const limb> minuend)
    {
        target.resize(minuend.size(), 0);
        std::ranges::fold_left(std::views::zip(target, minuend), word{0},
            [](word borrowed, std::tuple<limb&, const limb&> digits) {
                auto [difference, digit] = digits;
                const word result = word{digit} - difference - borrowed;
                difference = static_cast<limb>(result);
                return (result >> LIMB_BITS) & 1;
            });
    }

    constexpr bool big_integer::multiply_subtract_(std::span<limb> target, std::span<const limb> divisor, word digit) noexcept
    {
        // Each step subtracts the low half of digit * divisor_i and carries its high half,
        // the borrow kept signed as in [Warren, Hacker's Delight, 9-2].
        const std::int64_t borrow = std::ranges::fold_left(std::views::zip(target, divisor), std::int64_t{0},
            [digit = digit](std::int64_t borrowed, std::tuple<limb&, const limb&> digits) {
                auto [difference, factor] = digits;
                const word product = digit * factor;
                const std::int64_t result =
                    static_cast<std::int64_t>(difference) - borrowed - static_cast<std::int64_t>(product & (BASE - 1));
                difference = static_cast<limb>(result);
                return static_cast<std::int64_t>(product >> LIMB_BITS) - (result >> LIMB_BITS);
            });
        limb& top = target[divisor.size()];
        const std::int64_t result = static_cast<std::int64_t>(top) - borrow;
        top = static_cast<limb>(result);
        return result < 0;
    }

    constexpr void big_integer::add_signed_(std::span<const limb> magnitude, bool negative)
    {
        if (magnitude.empty())
            return;
        // x + x and x - x read the digits they are about to change.
        if (magnitude.data() == magnitude_.data())
        {
            if (negative == negative_)
                *this <<= 1;
            else
                *this = big_integer{};
            return;
        }
        if (magnitude_.empty() || negative == negative_)
        {
            magnitude_.resize(std::max(magnitude_.size(), magnitude.size()) + 1, 0);
            negative_ = negative;
            add_into_(magnitude_, magnitude);
        }
        else if (compare_magnitudes_(magnitude_, magnitude) >= 0)
            subtract_from_(magnitude_, magnitude);
        else
        {
            subtract_reversed_(magnitude_, magnitude);
            negative_ = negative;
        }
        trim_();
        negative_ = negative_ && !magnitude_.empty();
    }

    constexpr std::vector<big_integer::limb> big_integer::multiply_magnitudes_(
        std::span<const limb> left, std::span<const limb> right)
    {
        if (left.empty() || right.empty())
            return {};
        std::vector<limb> result(left.size() + right.size(), 0);
        std::ranges::for_each(descartes_compat::enumerate(left),
            [result = std::span<limb>{result}, right = right](std::tuple<std::ptrdiff_t, const limb&> row) {
                const auto [shift, digit] = row;
                const std::span<limb> partial = result.subspan(static_cast<std::size_t>(shift), right.size() + 1);
                partial.back() = static_cast<limb>(multiply_add_(partial.first(right.size()), right, digit));
            });
        return trimmed_(std::move(result));
    }

    constexpr std::pair<std::vector<big_integer::limb>, std::vector<big_integer::limb>>
    big_integer::divide_magnitudes_(std::span<const limb> dividend, std::span<const limb> divisor)
    {
        if (compare_magnitudes_(dividend, divisor) < 0)
            return {{}, std::ranges::to<std::vector>(dividend)};
        const std::size_t n = divisor.size();
        if (n == 1)
        {
            big_integer quotient;
            quotient.magnitude_ = std::ranges::to<std::vector>(dividend);
            const limb remainder = quotient.divide_small_(divisor.front());
            return {std::move(quotient.magnitude_), trimmed_({remainder})};
        }
        // Step D1: normalise so that the divisor's leading digit has its top bit set.
        const int shift = std::countl_zero(divisor.back());
        std::vector<limb> v = std::ranges::to<std::vector>(divisor);
        // The extra limb receives the dividend's shifted-out bits.
        std::vector<limb> u = std::ranges::to<std::vector>(dividend);
        u.push_back(0);
        if (shift != 0)
        {
            shift_left_(v, shift);
            shift_left_(u, shift);
        }
        // Steps D2-D7: one quotient digit per window, most significant first.
        std::vector<limb> quotient(dividend.size() - n + 1);
        std::ranges::for_each(std::views::iota(std::size_t{0}, quotient.size()) | std::views::reverse,
            [u = std::span<limb>{u}, v = std::span<const limb>{v}, quotient = std::span<limb>{quotient}, n = n](std::size_t j) {
                quotient[j] = divide_window_(u.subspan(j, n + 1), v);
            });
        // Step D8: unnormalise the remainder.
        const std::span<limb> remainder = std::span<limb>{u}.first(n);
        if (shift != 0)
            shift_right_(remainder, shift);
        return {trimmed_(std::move(quotient)), trimmed_(std::ranges::to<std::vector>(remainder))};
    }

    constexpr big_integer::limb big_integer::divide_window_(std::span<limb> window, std::span<const limb> divisor) noexcept
    {
        const std::size_t n = divisor.size();
        // Step D3: estimate from the top two digits; by Knuth's theorem 4.3.1B the
        // estimate exceeds the digit by at most two, so the test runs at most twice.
        const word numerator = word{window[n]} << LIMB_BITS | window[n - 1];
        word estimate = numerator / divisor[n - 1];
        word rest = numerator % divisor[n - 1];
        const std::predicate<word, word> auto too_large = [window = window, divisor = divisor, n = n](word digit, word remainder) {
            return digit >= BASE || digit * divisor[n - 2] > (remainder << LIMB_BITS | window[n - 2]);
        };
        if (too_large(estimate, rest))
        {
            --estimate;
            rest += divisor[n - 1];
            if (rest < BASE && too_large(estimate, rest))
                --estimate;
        }
        // Steps D4-D6: subtract estimate * divisor, adding the divisor back if that went below zero.
        if (multiply_subtract_(window, divisor, estimate))
        {
            --estimate;
            // The carry out cancels the borrow of the subtraction.
            add_into_(window, divisor);
        }
        return static_cast<limb>(estimate);
    }

    constexpr std::vector<big_integer::limb> big_integer::trimmed_(std::vector<limb> digits) noexcept
    {
        const std::ranges::subrange<std::vector<limb>::iterator> last_nonzero =
            std::ranges::find_last_if(digits, [](limb digit) { return digit != 0; });
        digits.erase(last_nonzero.empty() ? digits.begin() : std::ranges::next(last_nonzero.begin()), digits.end());
        return digits;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_BIG_INTEGER_HPP
