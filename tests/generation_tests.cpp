#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/generation.hpp"
#include "descartes_orbit_ball/input_check.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/properties.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::exact;
    using descartes_test::registration;

    constexpr std::array<int, 2> ANY_FIXED{0, 1};
    constexpr std::array<int, 1> ONE_FIXED{1};
    constexpr std::array<int, 1> NO_FIXED{0};

    // R_K straight from its definition (section 2 of test_generation): ascending primitive
    // reduced Descartes quadruples with sigma > 0 and v_0 in -K..-1, searched up to the bound
    // 4K^2/3 + 3K of theorem 2(d). It does not use the parametrization theorem.
    [[nodiscard]] std::set<ball::exact_quadruple> enumerated_roots(long long bound)
    {
        const long long largest = 4 * bound * bound / 3 + 3 * bound;
        std::set<ball::exact_quadruple> roots;
        std::ranges::for_each(descartes_compat::cartesian_product(std::views::iota(1LL, bound + 1),
                                  std::views::iota(0LL, largest + 1), std::views::iota(0LL, largest + 1)),
            [roots = std::ref(roots), largest = largest](std::tuple<long long, long long, long long> head) {
                const auto [n, first, second] = head;
                if (second < first)
                    return;
                // v_3 solves the Descartes equation for the other three: v_3 = t +- sqrt(2(t^2 - u)).
                const long long t = -n + first + second;
                const long long u = n * n + first * first + second * second;
                const long long discriminant = 2 * (t * t - u);
                if (discriminant < 0)
                    return;
                const long long root = std::llround(std::sqrt(static_cast<double>(discriminant)));
                if (root * root != discriminant)
                    return;
                std::ranges::for_each(std::array{t - root, t + root}, [roots = roots, largest = largest, n = n, first = first,
                                                                     second = second](long long last) {
                    const ball::exact_quadruple v = exact(-n, first, second, last);
                    if (last < second || last > largest || ball::sum(v).sign() <= 0 || last > -n + first + second
                        || ball::gcd(v) != 1 || ball::form(v).sign() != 0)
                        return;
                    roots.get().insert(v);
                });
            });
        return roots;
    }

    // Pearson's statistic of the counts against equal probabilities.
    [[nodiscard]] double chi_square(const std::map<ball::exact_quadruple, std::size_t>& counts, std::size_t outcomes, std::size_t samples)
    {
        const double expected = static_cast<double>(samples) / static_cast<double>(outcomes);
        const double seen = std::ranges::fold_left(counts | std::views::values, 0.0, [expected = expected](double total, std::size_t count) {
            const double difference = static_cast<double>(count) - expected;
            return total + difference * difference / expected;
        });
        return seen + static_cast<double>(outcomes - counts.size()) * expected;
    }

    // A bound the statistic exceeds with negligible probability: mean + 8 standard deviations.
    [[nodiscard]] double chi_square_bound(std::size_t outcomes)
    {
        const double freedom = static_cast<double>(outcomes - 1);
        return freedom + 8 * std::sqrt(2 * freedom);
    }

    const registration parametrization_lists_the_roots{"the parametrization gives exactly the roots of R_K", [](checks& check) {
        constexpr long long BOUND = 6;
        std::set<ball::exact_quadruple> parametrized;
        std::ranges::for_each(descartes_compat::cartesian_product(std::views::iota(1LL, BOUND + 1), std::views::iota(0LL, BOUND + 1),
                                  std::views::iota(1LL, 2 * BOUND + 1)),
            [parametrized = std::ref(parametrized)](std::tuple<long long, long long, long long> triple) {
                const auto [n, m, first] = triple;
                const long long norm = n * n + m * m;
                if (2 * m <= first && norm % first == 0 && first <= norm / first && std::gcd(std::gcd(n, first), norm / first) == 1)
                    parametrized.get().insert(ball::root_parameters{n, m, first, norm / first}.quadruple());
            });
        check.expect(parametrized == enumerated_roots(BOUND), "R_6 by the parametrization and by definition");
    }};

    const registration sample_root_is_uniform{"sample_root chooses each root of R_K^Omega equally often", [](checks& check) {
        constexpr long long BOUND = 6;
        const std::set<ball::exact_quadruple> roots = enumerated_roots(BOUND);
        std::mt19937_64 engine{20261027};
        std::map<ball::exact_quadruple, std::size_t> counts;
        const std::size_t samples = 400 * roots.size();
        std::ranges::for_each(std::views::iota(std::size_t{0}, samples), [counts = std::ref(counts), engine = std::ref(engine)](std::size_t) {
            ++counts.get()[ball::sample_root(BOUND, ANY_FIXED, engine.get()).quadruple()];
        });
        check.expect(std::ranges::all_of(counts | std::views::keys, [roots = std::cref(roots)](const ball::exact_quadruple& v) {
            return roots.get().contains(v);
        }), "every sample lies in R_K");
        check.expect(chi_square(counts, roots.size(), samples) < chi_square_bound(roots.size()), "chi-square within its bound");
    }};

    const registration fixed_label_choice{"Omega selects roots by their fixed labels (lemma 6, theorem 2(a))", [](checks& check) {
        std::mt19937_64 engine{7};
        const auto only = [engine = std::ref(engine)](std::span<const int> allowed) {
            std::array<ball::root_parameters, 200> draws;
            std::ranges::generate(draws, [engine = engine, allowed = allowed] { return ball::sample_root(5, allowed, engine.get()); });
            return std::ranges::all_of(draws, [allowed = allowed](const ball::root_parameters& chosen) {
                const ball::reduction reduced = ball::reduce(chosen.quadruple());
                return reduced.steps == 0 && static_cast<int>(reduced.fixed.count()) == chosen.fixed_labels()
                    && std::ranges::contains(allowed, chosen.fixed_labels());
            });
        };
        check.expect(only(ONE_FIXED), "Omega = {1}");
        check.expect(only(NO_FIXED), "Omega = {0}");
        check.throws<std::invalid_argument>([engine = std::ref(engine)] { (void)ball::sample_root(2, NO_FIXED, engine.get()); });
        // |R_K^{1}| >= K (theorem 2(a)).
        check.expect(std::ranges::count_if(enumerated_roots(8), [](const ball::exact_quadruple& v) {
            return ball::reduce(v).fixed.count() == 1;
        }) >= 8, "R_8 has at least 8 roots with one fixed label");
    }};

    const registration walk_reaches_layer_t_uniformly{"walk(b, t) reaches each quadruple of L_t(b) equally often", [](checks& check) {
        std::mt19937_64 engine{11};
        // |L_t(b)| = (4 - omega) 3^(t - 1) (theorem 3): 9 for (-1,2,2,3) at t = 2, 36 for (-3,5,8,8) at t = 3.
        const std::array<std::tuple<ball::exact_quadruple, std::size_t, std::size_t>, 2> cases{{
            {exact(-1, 2, 2, 3), 2, 9},
            {exact(-3, 5, 8, 8), 3, 36},
        }};
        std::ranges::for_each(cases, [check = std::ref(check), engine = std::ref(engine)](
                                         const std::tuple<ball::exact_quadruple, std::size_t, std::size_t>& walked) {
            const auto& [start, steps, layer] = walked;
            std::map<ball::exact_quadruple, std::size_t> counts;
            const std::size_t samples = 400 * layer;
            std::ranges::for_each(std::views::iota(std::size_t{0}, samples),
                [counts = std::ref(counts), engine = engine, start = std::cref(start), steps = steps](std::size_t) {
                    ++counts.get()[ball::walk(start.get(), steps, engine.get())];
                });
            check.get().equal(counts.size(), layer);
            check.get().expect(std::ranges::all_of(counts | std::views::keys,
                                   [start = std::cref(start), steps = steps](const ball::exact_quadruple& c) {
                                       const ball::reduction reduced = ball::reduce(c);
                                       return reduced.reduced == start.get() && reduced.steps == steps;
                                   }),
                "rho(c, b) = t");
            check.get().expect(chi_square(counts, layer, samples) < chi_square_bound(layer), "chi-square within its bound");
        });
    }};

    const registration generated_inputs_have_theorem_4{"generated inputs have the properties of theorem 4 and pass check_input",
        [](checks& check) {
            std::mt19937_64 engine{2026};
            const std::array<ball::big_integer, 3> scales{1, -3, ball::big_integer{1} << 70};
            std::ranges::for_each(descartes_compat::cartesian_product(scales, std::array<std::size_t, 3>{0, 1, 4}),
                [check = std::ref(check), engine = std::ref(engine)](std::tuple<const ball::big_integer&, const std::size_t&> parameters) {
                    const auto& [scale, steps] = parameters;
                    const ball::generated_input input = ball::generate(10, ANY_FIXED, steps, scale, engine.get());
                    const ball::reduction reduced = ball::reduce(input.b0);
                    check.get().expect(ball::form(input.b0).sign() == 0 && !ball::is_zero(input.b0), "a nonzero Descartes quadruple");
                    check.get().expect(ball::gcd(input.b0) == ball::abs(scale), "gcd(b0) = |k|");
                    check.get().equal(ball::sum(input.b0).sign(), scale.sign());
                    check.get().expect(reduced.reduced == ball::scaled(ball::permuted(input.root, input.arrangement), scale),
                        "the reduced quadruple is k v^pi");
                    check.get().equal(reduced.steps, steps);
                    check.get().equal(static_cast<int>(reduced.fixed.count()), input.fixed_labels);
                    check.get().expect(ball::check_input(input.b0, 10, ANY_FIXED, static_cast<long long>(steps), scale, input.root,
                                           input.fixed_labels)
                            == ball::input_verdict::ACCEPTED,
                        "check_input accepts it");
                });
        }};

    const registration check_input_rejects_each_condition{"check_input refuses each violated condition at its step",
        [](checks& check) {
            std::mt19937_64 engine{5};
            const ball::generated_input input = ball::generate(10, ANY_FIXED, 3, -2, engine);
            const ball::exact_quadruple& b0 = input.b0;
            const ball::exact_quadruple& v = input.root;
            const int omega = input.fixed_labels;
            const std::array<int, 1> wrong_count{2};
            const std::array<int, 1> other_count{1 - omega};
            check.equal(ball::check_input(b0, 0, ANY_FIXED, 3, -2, v, omega), ball::input_verdict::INVALID_PARAMETERS);
            check.equal(ball::check_input(b0, 10, wrong_count, 3, -2, v, omega), ball::input_verdict::INVALID_PARAMETERS);
            check.equal(ball::check_input(b0, 2, NO_FIXED, 3, -2, v, omega), ball::input_verdict::INVALID_PARAMETERS);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, -1, -2, v, omega), ball::input_verdict::INVALID_PARAMETERS);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 3, 0, v, omega), ball::input_verdict::INVALID_PARAMETERS);
            check.equal(ball::check_input(exact(0, 0, 0, 0), 10, ANY_FIXED, 3, -2, v, omega), ball::input_verdict::NOT_DESCARTES);
            check.equal(ball::check_input(exact(1, 2, 3, 4), 10, ANY_FIXED, 3, -2, v, omega), ball::input_verdict::NOT_DESCARTES);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 3, -4, v, omega), ball::input_verdict::WRONG_SCALE);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 3, 2, v, omega), ball::input_verdict::WRONG_SCALE);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 3, -2, exact(-3, 5, 8, 8) == v ? exact(-1, 2, 2, 3) : exact(-3, 5, 8, 8), omega),
                ball::input_verdict::WRONG_ROOT);
            // v_0 = -n < -1 lies outside -K..-1 for K = 1, which still admits Omega = {0, 1}.
            if (v[0] != -1)
                check.equal(ball::check_input(b0, 1, ANY_FIXED, 3, -2, v, omega), ball::input_verdict::WRONG_ROOT);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 4, -2, v, omega), ball::input_verdict::WRONG_WALK);
            check.equal(ball::check_input(b0, 10, ANY_FIXED, 3, -2, v, 1 - omega), ball::input_verdict::WRONG_WALK);
            check.equal(ball::check_input(b0, 10, other_count, 3, -2, v, omega), ball::input_verdict::WRONG_WALK);
        }};

    const registration controls_keep_their_fixed_labels{"control inputs keep omega and put l_* at t (lemma 11)", [](checks& check) {
        std::mt19937_64 engine{3};
        const std::array<int, 3> fixed_counts{2, 1, 0};
        std::ranges::for_each(fixed_counts, [check = std::ref(check), engine = std::ref(engine)](int fixed) {
                const ball::exact_quadruple b0 =
                    ball::control_input(ball::control_root(fixed), ball::random_permutation(engine.get()), 5, -7, engine.get());
                const ball::reduction reduced = ball::reduce(b0);
                check.get().equal(reduced.fixed.count(), static_cast<std::size_t>(fixed));
                check.get().equal(reduced.steps, std::size_t{5});
                check.get().equal(ball::sum(b0).sign(), -1);
            });
        check.throws<std::invalid_argument>([] { (void)ball::control_root(3); });
    }};

    const registration radius_reaches_the_target{"the radius of lemma 10 is the least with phi(d) >= phi_*", [](checks& check) {
        // phi(d) = (3^(d+1) - 1)/2 for (-1,2,2,3) and 2 3^d - 1 for (-3,5,8,8) (theorem M2).
        check.equal(ball::radius_for_entries(exact(-1, 2, 2, 3), 40), std::size_t{3});
        check.equal(ball::radius_for_entries(exact(-1, 2, 2, 3), 41), std::size_t{4});
        check.equal(ball::radius_for_entries(exact(-3, 5, 8, 8), 17), std::size_t{2});
        check.equal(ball::radius_for_entries(exact(-3, 5, 8, 8), 18), std::size_t{3});
        check.equal(ball::radius_for_entries(exact(-3, 5, 8, 8), 1), std::size_t{0});
        check.throws<std::length_error>([] { (void)ball::radius_for_entries(exact(-3, 5, 8, 8), ~std::size_t{0}); });
    }};

    const registration closed_form_matches_the_layout{"phi(d) by theorem M2 equals the layout's m", [](checks& check) {
        std::ranges::for_each(descartes_test::inputs(), [check = std::ref(check)](const descartes_test::input& entry) {
            const ball::reduction reduced = ball::reduce(entry.b0);
            const std::optional<std::size_t> special =
                reduced.fixed.none() ? std::nullopt : std::optional<std::size_t>{reduced.steps};
            check.get().equal(ball::ball_entries(entry.radius, special, static_cast<int>(reduced.fixed.count())),
                descartes_test::keyed_ball(entry.b0, entry.radius).size());
        });
    }};
} // namespace
