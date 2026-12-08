#ifndef DESCARTES_ORBIT_BALL_GENERATION_HPP
#define DESCARTES_ORBIT_BALL_GENERATION_HPP

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/quadruple.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>

// The inputs of sections 2 and 3 of test_generation: a uniformly chosen integral
// Apollonian packing, its arrangement, a walk away from its root quadruple, a scale.
namespace descartes_orbit_ball
{
    // The largest K for which every number of sample_root, at most 4K^2/3 + 3K (theorem 2(d)
    // of test_generation), and every bound it compares, at most 4K^2, fits a long long.
    inline constexpr long long MAX_PACKING_BOUND = (1LL << 30) - 1;

    // The condition of theorem 4: K >= 1, Omega within {0, 1} with R_K^Omega nonempty
    // (theorem 2(a): 1 in Omega, or 0 in Omega and K >= 3), t >= 0 and k != 0.
    [[nodiscard]] inline bool valid_generation(long long bound, std::span<const int> fixed_label_counts,
        long long steps, const big_integer& scale)
    {
        const std::predicate<int> auto allowed = [fixed_label_counts = fixed_label_counts](int count) {
            return std::ranges::contains(fixed_label_counts, count);
        };
        return bound >= 1 && steps >= 0 && scale.sign() != 0
            && std::ranges::all_of(fixed_label_counts, [](int count) { return count == 0 || count == 1; })
            && (allowed(1) || (allowed(0) && bound >= 3));
    }

    // A solution (n, m, d1, d2) of the system of the parametrization theorem
    // [Graham et al. 2003, theorem 4.1]: n^2 + m^2 = d1 d2, 0 <= 2m <= d1 <= d2, gcd(n, d1, d2) = 1.
    struct [[nodiscard]] root_parameters
    {
        long long n;
        long long m;
        long long first_divisor;
        long long second_divisor;

        // v(n, m, d1, d2) = (-n, n + d1, n + d2, n + d1 + d2 - 2m), ascending.
        [[nodiscard]] exact_quadruple quadruple() const
        {
            return {big_integer{-n}, big_integer{n + first_divisor}, big_integer{n + second_divisor},
                big_integer{n + first_divisor + second_divisor - 2 * m}};
        }

        // The fixed labels of v: one (label 3) when m = 0, none otherwise (lemma 6).
        [[nodiscard]] constexpr int fixed_labels() const noexcept { return m == 0 ? 1 : 0; }
    };

    namespace detail
    {
        // max{x in first..limit : holds(x)} for a predicate that holds from first up to its answer.
        [[nodiscard]] inline long long largest(long long first, long long limit, std::predicate<long long> auto holds)
        {
            const std::ranges::iota_view<long long, long long> candidates{first, limit + 1};
            const auto past = std::ranges::partition_point(candidates, holds);
            return first + static_cast<long long>(past - candidates.begin()) - 1;
        }
    } // namespace detail

    // sample_root(K, Omega) (theorem 1 of test_generation): each ascending primitive root
    // quadruple v with v_0 in -K..-1 and [m = 0] in Omega, with equal probabilities.
    template<std::uniform_random_bit_generator Engine>
    root_parameters sample_root(long long bound, std::span<const int> fixed_label_counts, Engine& engine)
    {
        if (!valid_generation(bound, fixed_label_counts, 0, 1) || bound > MAX_PACKING_BOUND)
            throw std::invalid_argument{"sample_root needs 1 <= K <= MAX_PACKING_BOUND and a nonempty R_K^Omega"};
        const long long square = bound * bound;
        // M_K = max{m >= 0 : 3m^2 <= K^2} <= K and D_K = max{d' >= 1 : 3d'^2 <= 4K^2} <= 7K/6 + 1.
        const long long m_limit = detail::largest(0, bound, [square = square](long long m) { return 3 * m * m <= square; });
        const long long d_limit = detail::largest(1, bound + bound / 6 + 1,
            [square = square](long long d) { return 3 * d * d <= 4 * square; });
        std::uniform_int_distribution<long long> choose_n{1, bound};
        std::uniform_int_distribution<long long> choose_m{0, m_limit};
        std::uniform_int_distribution<long long> choose_d{1, d_limit};
        // The listing's loop: draw until the triple solves the system.
        while (true)
        {
            const long long n = choose_n(engine);
            const long long m = choose_m(engine);
            const long long first = choose_d(engine);
            const long long norm = n * n + m * m;
            if (2 * m > first || !std::ranges::contains(fixed_label_counts, m == 0 ? 1 : 0) || norm % first != 0)
                continue;
            const long long second = norm / first;
            if (first <= second && std::gcd(std::gcd(n, first), second) == 1)
                return {n, m, first, second};
        }
    }

    // walk(b, t) (theorem 3 of test_generation): t steps from b, never back along the previous
    // edge and never along a fixed label; from a reduced b each quadruple of L_t(b) is equally likely.
    template<std::uniform_random_bit_generator Engine>
    [[nodiscard]] exact_quadruple walk(const exact_quadruple& b, std::size_t steps, Engine& engine)
    {
        exact_quadruple current = b;
        std::ranges::for_each(std::views::iota(std::size_t{0}, steps),
            [current = std::ref(current), previous = LABELS, engine = std::ref(engine)](std::size_t) mutable {
                auto& vertex = current.get();
                const big_integer sigma = sum(vertex);
                std::array<int, LABELS> moves;
                const auto past = std::ranges::copy_if(std::views::iota(0, LABELS), moves.begin(),
                    [vertex = std::cref(vertex), sigma = std::cref(sigma), previous = previous](int j) {
                        return j != previous && reflected_coordinate(vertex.get(), sigma.get(), j) != vertex.get()[j];
                    }).out;
                if (past == moves.begin())
                    throw std::invalid_argument{"the walk has no available reflection"};
                std::uniform_int_distribution<std::ptrdiff_t> choose{0, past - moves.begin() - 1};
                const int label = moves[choose(engine.get())];
                vertex[label] = reflected_coordinate(vertex, sigma, label);
                previous = label;
            });
        return current;
    }

    // A uniformly chosen permutation of the labels (lemma 8 of test_generation).
    template<std::uniform_random_bit_generator Engine>
    [[nodiscard]] permutation random_permutation(Engine& engine)
    {
        permutation pi{0, 1, 2, 3};
        std::ranges::shuffle(pi, engine);
        return pi;
    }

    // The input b0 = k walk(v^pi, t) and the choices that made it (theorem 4 of test_generation).
    struct [[nodiscard]] generated_input
    {
        exact_quadruple b0;
        exact_quadruple root;
        permutation arrangement;
        int fixed_labels;
    };

    // generate(K, Omega, t, k) (theorem 4 of test_generation).
    template<std::uniform_random_bit_generator Engine>
    generated_input generate(long long bound, std::span<const int> fixed_label_counts, std::size_t steps,
        const big_integer& scale, Engine& engine)
    {
        if (!valid_generation(bound, fixed_label_counts, static_cast<long long>(steps), scale))
            throw std::invalid_argument{"generate needs the parameters of theorem 4"};
        const root_parameters parameters = sample_root(bound, fixed_label_counts, engine);
        const exact_quadruple root = parameters.quadruple();
        const permutation arrangement = random_permutation(engine);
        return {scaled(walk(permuted(root, arrangement), steps, engine), scale), root, arrangement, parameters.fixed_labels()};
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_GENERATION_HPP
