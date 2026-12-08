#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/verification.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "oracle.hpp"
#include "sequential_results.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <iterator>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::exact;
    using descartes_test::input;
    using descartes_test::inputs;
    using descartes_test::oracle_record;
    using descartes_test::registration;
    using descartes_test::sequential_deltas;
    using descartes_test::sequential_records;
    using descartes_test::with_zero_orbit;

    // The values one at a time, as an input range that can be read only once.
    template<typename Value>
    descartes_compat::generator<const Value&> read_once(const std::vector<Value>& values)
    {
        for (const auto& value : values) co_yield value;
    }

    // delta_i = (c_i)_{j_i} of the oracle's records, i >= 1.
    template<int W>
    [[nodiscard]] std::vector<ball::fixed_integer<W>> replaced_coordinates(const std::vector<ball::record<W>>& records)
    {
        return records | std::views::drop(1) | std::views::transform([](const ball::record<W>& entry) {
            return entry.coordinates[entry.label];
        }) | std::ranges::to<std::vector>();
    }

    const registration sequential_program_matches_the_keyed_program{
        "the program without keys gives the records of the program with keys", [](checks& check) {
            std::ranges::for_each(with_zero_orbit(), [check = std::ref(check)](const input& entry) {
                ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, entry = std::cref(entry)]<int W>() {
                    const std::vector<ball::record<W>> expected =
                        descartes_test::in_words<W>(descartes_test::keyed_ball(entry.get().b0, entry.get().radius));
                    const std::vector<ball::record<W>> built = sequential_records(*ball::encoded<W>(entry.get().b0), entry.get().radius);
                    check.get().expect(built == expected, entry.get().name + ": (N_i)");
                });
            });
        }};

    const registration coordinate_program_matches_the_records{
        "the one-coordinate program gives the replaced coordinates of the records", [](checks& check) {
            std::ranges::for_each(with_zero_orbit(), [check = std::ref(check)](const input& entry) {
                ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, entry = std::cref(entry)]<int W>() {
                    const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                    const std::vector<ball::record<W>> expected =
                        descartes_test::in_words<W>(descartes_test::keyed_ball(entry.get().b0, entry.get().radius));
                    check.get().expect(sequential_deltas(b0, entry.get().radius) == replaced_coordinates(expected),
                        entry.get().name + ": delta_i");
                });
            });
        }};

    const registration verify_accepts_the_sequential_records{"verify accepts the records of the sequential program",
        [](checks& check) {
            std::ranges::for_each(with_zero_orbit(), [check = std::ref(check)](const input& entry) {
                ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, entry = std::cref(entry)]<int W>() {
                    const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                    const std::vector<ball::record<W>> records = sequential_records(b0, entry.get().radius);
                    check.get().expect(ball::verify(b0, entry.get().radius, read_once(records)) == ball::verdict::ACCEPTED,
                        entry.get().name + ": verify");
                    check.get().expect(ball::verify_one(b0, entry.get().radius, read_once(replaced_coordinates(records)))
                            == ball::verdict::ACCEPTED,
                        entry.get().name + ": verify_one");
                });
            });
        }};

    const registration verify_handles_an_overflowing_sum{"verify carries the sum modulo the coordinate width", [](checks& check) {
        constexpr long long k = std::numeric_limits<long long>::max() / 12;
        const auto root = exact(0, 0, k, k);
        const auto b0 = *ball::encoded<1>(root);
        const auto records = descartes_test::in_words<1>(descartes_test::keyed_ball(root, 2));
        check.expect(ball::verify(b0, 2, read_once(records)) == ball::verdict::ACCEPTED, "full records");
        check.expect(ball::verify_one(b0, 2, read_once(replaced_coordinates(records))) == ball::verdict::ACCEPTED, "coordinates");
    }};

    // One change to the records of (15,38,110,3), d = 5, per field and per kind of sequence fault.
    struct corruption
    {
        std::string name;
        void (*apply)(std::vector<ball::record<1>>&);
    };

    [[nodiscard]] std::array<corruption, 10> record_corruptions()
    {
        return {{
            {"empty", [](std::vector<ball::record<1>>& records) { records.clear(); }},
            {"last record missing", [](std::vector<ball::record<1>>& records) { records.pop_back(); }},
            {"a record too many", [](std::vector<ball::record<1>>& records) { records.push_back(records.back()); }},
            {"two records of a layer swapped", [](std::vector<ball::record<1>>& records) { std::ranges::swap(records[5], records[6]); }},
            {"a parent off by one", [](std::vector<ball::record<1>>& records) { ++records[20].parent; }},
            {"a label changed", [](std::vector<ball::record<1>>& records) { records[20].label ^= 1; }},
            {"a distance changed", [](std::vector<ball::record<1>>& records) { ++records[20].distance; }},
            {"a coordinate changed", [](std::vector<ball::record<1>>& records) { records[30].coordinates[1].words[0] ^= 2; }},
            {"the root changed", [](std::vector<ball::record<1>>& records) { records[0].coordinates[0].words[0] ^= 2; }},
            {"the root's label changed", [](std::vector<ball::record<1>>& records) { records[0].label = 0; }},
        }};
    }

    const registration verify_rejects_every_change{"verify rejects a sequence differing in one record", [](checks& check) {
        const ball::quadruple<1> b0 = *ball::encoded<1>(exact(15, 38, 110, 3));
        const std::vector<ball::record<1>> records = sequential_records(b0, 5);
        std::ranges::for_each(record_corruptions(), [check = std::ref(check), b0 = b0, records = std::cref(records)](const corruption& change) {
            std::vector<ball::record<1>> corrupted = records.get();
            change.apply(corrupted);
            check.get().expect(ball::verify(b0, 5, read_once(corrupted)) == ball::verdict::REJECTED, change.name);
        });
    }};

    const registration verify_one_rejects_every_change{"verify_one rejects a sequence differing in one number", [](checks& check) {
        const ball::quadruple<1> b0 = *ball::encoded<1>(exact(15, 38, 110, 3));
        const std::vector<ball::fixed_integer<1>> replaced = sequential_deltas(b0, 5);
        using change = void (*)(std::vector<ball::fixed_integer<1>>&);
        const std::array<std::pair<std::string, change>, 5> changes{{
            {"empty", [](std::vector<ball::fixed_integer<1>>& values) { values.clear(); }},
            {"last number missing", [](std::vector<ball::fixed_integer<1>>& values) { values.pop_back(); }},
            {"a number too many", [](std::vector<ball::fixed_integer<1>>& values) { values.push_back(values.back()); }},
            {"two numbers swapped", [](std::vector<ball::fixed_integer<1>>& values) { std::ranges::swap(values[4], values[9]); }},
            {"a number changed", [](std::vector<ball::fixed_integer<1>>& values) { values[30].words[0] ^= 2; }},
        }};
        std::ranges::for_each(changes, [check = std::ref(check), b0 = b0, replaced = std::cref(replaced)](
                                           const std::pair<std::string, change>& corruption) {
            std::vector<ball::fixed_integer<1>> corrupted = replaced.get();
            corruption.second(corrupted);
            check.get().expect(ball::verify_one(b0, 5, read_once(corrupted)) == ball::verdict::REJECTED, corruption.first);
        });
    }};

    // A temporary destination dies with the call: build_ball hands back ranges::dangling (AM 116).
    static_assert(std::same_as<decltype(ball::build_ball(std::declval<const ball::quadruple<1>&>(), 0, std::vector<ball::record<1>>{})),
        std::ranges::dangling>);

    const registration short_destination_is_refused{"build_ball refuses a destination shorter than m", [](checks& check) {
        const ball::quadruple<1> b0 = *ball::encoded<1>(exact(-1, 2, 2, 3));
        std::vector<ball::record<1>> records(ball::entries_of(b0, 3) - 1);
        check.throws<std::length_error>([records = std::ref(records), b0 = b0] { (void)ball::build_ball(b0, 3, records.get()); });
    }};

    const registration zero_orbit_is_its_root{"the zero orbit's ball is its root alone", [](checks& check) {
        const ball::quadruple<1> zero{};
        check.equal(sequential_records(zero, 3).size(), std::size_t{1});
        const std::vector<ball::record<1>> doubled{ball::root_record(zero), ball::root_record(zero)};
        check.expect(ball::verify(zero, 3, read_once(doubled)) == ball::verdict::REJECTED, "two roots");
        const std::vector<ball::fixed_integer<1>> one_number{ball::fixed_integer<1>{}};
        check.expect(ball::verify_one(zero, 3, read_once(one_number)) == ball::verdict::REJECTED, "one number");
    }};
} // namespace
