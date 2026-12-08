#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "oracle.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::registration;

    // Expected values below were computed independently with Python's integers and
    // decimal module at 200 digits.

    const registration carries_cross_words{"a sum carries from one word into the next", [](checks& check) {
        const ball::fixed_integer<2> low_all_ones{{~ball::word{0}, 0}};
        const ball::fixed_integer<2> total = low_all_ones + ball::fixed_integer<2>::of(1);
        check.equal(total.words[0], ball::word{0});
        check.equal(total.words[1], ball::word{1});
    }};

    const registration borrows_cross_words{"a difference borrows from the next word", [](checks& check) {
        const ball::fixed_integer<3> two_to_128{{0, 0, 1}};
        const ball::fixed_integer<3> difference = two_to_128 - ball::fixed_integer<3>::of(1);
        check.equal(difference.words[0], ~ball::word{0});
        check.equal(difference.words[1], ~ball::word{0});
        check.equal(difference.words[2], ball::word{0});
    }};

    const registration negation_is_twos_complement{"negating gives the two's complement", [](checks& check) {
        check.expect(-ball::fixed_integer<2>::of(5) == ball::fixed_integer<2>::of(-5), "-(5) = -5");
        check.expect((-ball::fixed_integer<2>::of(-7)).words == ball::fixed_integer<2>::of(7).words, "-(-7) = 7");
        check.expect(-ball::fixed_integer<2>{} == ball::fixed_integer<2>{}, "-0 = 0");
    }};

    const registration order_is_signed{"words order as two's-complement integers", [](checks& check) {
        const ball::fixed_integer<2> minus_one = ball::fixed_integer<2>::of(-1);
        const ball::fixed_integer<2> two_to_64{{0, 1}};
        check.expect(minus_one < ball::fixed_integer<2>{}, "-1 < 0");
        check.expect(ball::fixed_integer<2>::of(3) < two_to_64, "3 < 2^64");
        check.expect(-two_to_64 < minus_one, "-2^64 < -1");
        check.expect(ball::fixed_integer<2>::of(-3) < ball::fixed_integer<2>::of(-2), "-3 < -2");
    }};

    const registration sum_sign_survives_wrapping{"the sign of sigma is exact although sigma overflows I_W", [](checks& check) {
        const ball::fixed_integer<1> large = ball::fixed_integer<1>::of(0x7000'0000'0000'0000LL);
        const ball::quadruple<1> positive{large, large, large, ball::fixed_integer<1>{}};
        check.equal(ball::sum_sign(positive), 1);
        const ball::quadruple<1> negative{-large, -large, ball::fixed_integer<1>{}, ball::fixed_integer<1>::of(1)};
        check.equal(ball::sum_sign(negative), -1);
    }};

    const registration decimal_round_trip{"a decimal integer reads and prints back unchanged", [](checks& check) {
        // Digit counts 1, 1, 10, 39, 29, 31, 9 and 18 give full and partial leading groups of nine digits.
        const std::array<std::string_view, 8> texts{"0", "-1", "4294967296", "123456789012345678901234567890123456789",
            "-98765432109876543210987654321", "1000000000000000000000000000000", "123456789", "-987654321098765432"};
        std::ranges::for_each(texts, [check = std::ref(check)](std::string_view text) {
            check.get().equal(ball::big_integer{text}.to_string(), std::string{text});
        });
        check.equal(ball::big_integer{"-000"}.to_string(), std::string{"0"});
        check.equal(ball::big_integer{"+00012"}.to_string(), std::string{"12"});
    }};

    const registration rejects_malformed_decimals{"malformed decimal integers are rejected", [](checks& check) {
        const std::array<std::string_view, 5> texts{"", "-", "12a", "1.0", " 1"};
        std::ranges::for_each(texts, [check = std::ref(check)](std::string_view text) {
            check.get().throws<std::invalid_argument>([text = text] { (void)ball::big_integer{text}; });
        });
    }};

    const registration multiplies_large_integers{"products of large integers are exact", [](checks& check) {
        const ball::big_integer a{"123456789012345678901234567890123456789"};
        const ball::big_integer b{"-98765432109876543210987654321"};
        check.equal((a * b).to_string(),
            std::string{"-12193263113702179522618503273374485596336229233322374638011112635269"});
    }};

    const registration divides_toward_zero{"division truncates toward zero, the remainder has the dividend's sign",
        [](checks& check) {
            const ball::big_integer a{"123456789012345678901234567890123456789"};
            const ball::big_integer b{"-98765432109876543210987654321"};
            const ball::big_integer::division first = ball::big_integer::divide(a, b);
            check.equal(first.quotient.to_string(), std::string{"-1249999988"});
            check.equal(first.remainder.to_string(), std::string{"60185185206018518520725308641"});
            const ball::big_integer::division second = ball::big_integer::divide(-a, ball::power(7, 30));
            check.equal(second.quotient.to_string(), std::string{"-5477391415192"});
            check.equal(second.remainder.to_string(), std::string{"-16746707995178570646377981"});
            const ball::big_integer c = (ball::big_integer{1} << 200) + 12345;
            const ball::big_integer d = (ball::big_integer{1} << 130) - 1;
            const ball::big_integer::division third = ball::big_integer::divide(c, d);
            check.equal(third.quotient.to_string(), std::string{"1180591620717411303424"});
            check.equal(third.remainder.to_string(), std::string{"1180591620717411315769"});
            // These divisions overestimate a quotient digit by one and need step D6 of
            // Knuth's algorithm D (found by a Python model of the algorithm).
            const ball::big_integer::division add_back = ball::big_integer::divide(
                ball::big_integer{"12324395291156047046457884218807093275"},
                ball::big_integer{"39614081259914844949203625040"});
            check.equal(add_back.quotient.to_string(), std::string{"311111475"});
            check.equal(add_back.remainder.to_string(), std::string{"39614081259914844357265759275"});
            const ball::big_integer::division add_back_again = ball::big_integer::divide(
                ball::big_integer{"154778126097393699714863120535513606187"},
                ball::big_integer{"39614081258868561615338444893"});
            check.equal(add_back_again.quotient.to_string(), std::string{"3907149204"});
            check.equal(add_back_again.remainder.to_string(), std::string{"39614081258868561381230791015"});
            // These two need both corrections of step D3.
            const ball::big_integer::division corrected_twice = ball::big_integer::divide(
                ball::big_integer{"147058799598811091071084789665674488349"},
                ball::big_integer{"39614081275395409228825812110"});
            check.equal(corrected_twice.quotient.to_string(), std::string{"3712286006"});
            check.equal(corrected_twice.remainder.to_string(), std::string{"39614081274271475558136155689"});
            const ball::big_integer::division corrected_twice_again = ball::big_integer::divide(
                ball::big_integer{"145857460976791044161906247686187343728"},
                ball::big_integer{"39614081271984632874429550071"});
            check.equal(corrected_twice_again.quotient.to_string(), std::string{"3681959956"});
            check.equal(corrected_twice_again.remainder.to_string(), std::string{"39614081270895467981668386852"});
            check.throws<std::domain_error>([a = std::cref(a)] { (void)(a.get() / ball::big_integer{}); });
        }};

    const registration gcd_of_large_integers{"gcd of large integers", [](checks& check) {
        const ball::big_integer left = (ball::big_integer{1} << 64) * ball::power(3, 20) * 7;
        const ball::big_integer right = (ball::big_integer{1} << 70) * ball::power(3, 5) * 11;
        check.equal(ball::gcd(left, -right).to_string(), std::string{"4482558809911421042688"});
        check.equal(ball::gcd(ball::big_integer{}, ball::big_integer{-5}).to_string(), std::string{"5"});
    }};

    const registration encoding_bounds{"enc_W accepts exactly |z| < 2^(64W-1)", [](checks& check) {
        const ball::big_integer bound = ball::big_integer{1} << 63;
        check.expect(ball::encoded<1>(bound - 1).has_value(), "2^63 - 1 fits one word");
        check.expect(!ball::encoded<1>(bound).has_value(), "2^63 does not fit one word");
        check.expect(ball::encoded<1>(1 - bound).has_value(), "-(2^63 - 1) fits one word");
        check.expect(!ball::encoded<1>(-bound).has_value(), "-2^63 does not fit one word");
        check.expect(ball::encoded<2>(-bound).has_value(), "-2^63 fits two words");
        const std::array<ball::big_integer, 4> values{ball::big_integer{"-170141183460469231731687303715884105727"},
            ball::big_integer{"98765432109876543210987654321"}, ball::big_integer{-1}, ball::big_integer{}};
        check.expect(std::ranges::all_of(values, [](const ball::big_integer& value) {
            return ball::decoded(*ball::encoded<2>(value)) == value;
        }), "decoding inverts encoding");
    }};

    const registration width_matches_the_bound{"W(b0, d) is the least W of lemma M7", [](checks& check) {
        namespace oracle = descartes_test;
        // sigma(-1, 2, 2, 3) = 6: eta = 60 at d = 23 and 63 at d = 24.
        const ball::exact_quadruple integral = oracle::exact(-1, 2, 2, 3);
        check.equal(ball::magnitude_exponent(integral, 0), 2LL);
        check.equal(ball::magnitude_exponent(integral, 23), 60LL);
        check.equal(ball::required_words(integral, 23), 1);
        check.equal(ball::required_words(integral, 24), 2);
        // sigma(0, 0, 1, 1) = 2: eta = 0 at d = 0.
        check.equal(ball::magnitude_exponent(oracle::exact(0, 0, 1, 1), 0), 0LL);
        // Section M7.4: |sigma(b0)| <= 2^10 and d <= 21 give W = 1; |sigma(b0)| <= 2^40 and d <= 34 give W <= 2.
        const ball::exact_quadruple small = ball::scaled(oracle::exact(0, 0, 1, 1), ball::big_integer{1} << 9);
        check.equal(ball::required_words(small, 21), 1);
        check.equal(ball::required_words(small, 22), 2);
        const ball::exact_quadruple medium = ball::scaled(oracle::exact(0, 0, 1, 1), ball::big_integer{1} << 39);
        check.equal(ball::magnitude_exponent(medium, 34), 125LL);
        check.equal(ball::required_words(medium, 34), 2);
        check.equal(ball::required_words(medium, 35), 3);
        check.equal(ball::required_words(oracle::exact(0, 0, 0, 0), 9), 1);
    }};

    const registration scaling_reaches_a_width{"2^s b0 with the largest s of lemma 9(b) has width W*", [](checks& check) {
        const ball::exact_quadruple b0 = descartes_test::exact(-3, 5, 8, 8);
        const std::array<int, 4> targets{1, 2, 5, 32};
        std::ranges::for_each(targets, [check = std::ref(check), b0 = std::cref(b0)](int target) {
            const std::size_t s = ball::scale_exponent(b0.get(), 7, target);
            check.get().equal(ball::required_words(ball::scaled(b0.get(), ball::big_integer{1} << s), 7), target);
            check.get().equal(ball::required_words(ball::scaled(b0.get(), ball::big_integer{1} << (s + 1)), 7), target + 1);
        });
        check.throws<std::invalid_argument>([b0 = std::cref(b0)] { (void)ball::scale_exponent(b0.get(), 30, 1); });
    }};

    const registration dispatch_selects_the_width{"with_width runs the instantiation of the requested W", [](checks& check) {
        const std::array<int, 4> widths{1, 2, 17, ball::MAX_WORDS};
        check.expect(std::ranges::all_of(widths, [](int words) { return ball::with_width(words, []<int W>() { return W; }) == words; }),
            "the dispatched W is the requested one");
        check.throws<std::out_of_range>([] { (void)ball::with_width(ball::MAX_WORDS + 1, []<int W>() { return W; }); });
        check.throws<std::out_of_range>([] { (void)ball::with_width(0, []<int W>() { return W; }); });
    }};

    const registration exact_moves_keep_canonical_zero{"moving a negative exact integer leaves canonical zero", [](checks& check) {
        ball::big_integer original{"-4294967297"};
        ball::big_integer moved{std::move(original)};
        check.equal(original, ball::big_integer{});
        check.equal(original.sign(), 0);
        check.equal(moved.to_string(), std::string{"-4294967297"});
        original = std::move(moved);
        check.equal(moved, ball::big_integer{});
        check.equal(original.to_string(), std::string{"-4294967297"});
        check.equal(original.magnitude_word(std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1)), ball::word{0});
        check.equal((original << 33).to_string(), std::string{"-36893488156009037824"});
    }};
} // namespace
