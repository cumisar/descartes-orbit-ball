#ifndef DESCARTES_ORBIT_BALL_QUADRUPLE_HPP
#define DESCARTES_ORBIT_BALL_QUADRUPLE_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <functional>

namespace descartes_orbit_ball
{
    // What the reflection formula needs of a coordinate: an integer ring element.
    template<typename Integer>
    concept coordinate = std::regular<Integer> && requires(const Integer& left, const Integer& right) {
        { left + right } -> std::same_as<Integer>;
        { left - right } -> std::same_as<Integer>;
    };

    // A quadruple b = (b_0, b_1, b_2, b_3) (section M1).
    template<coordinate Integer>
    using quadruple_of = std::array<Integer, 4>;

    // The number of reflection labels j in 0..3.
    inline constexpr int LABELS = 4;

    // sigma(b).
    template<coordinate Integer>
    [[nodiscard]] constexpr Integer sum(const quadruple_of<Integer>& b)
    {
        return std::ranges::fold_left(b, Integer{}, std::plus<>{});
    }

    // The coordinate j of R_j(b), 2 sigma(b) - 3 b_j, from sigma(b) (section M1).
    template<coordinate Integer>
    [[nodiscard]] constexpr Integer reflected_coordinate(const quadruple_of<Integer>& b, const Integer& sigma, int j)
    {
        const Integer others = sigma - b[j];
        return others + others - b[j];
    }

    // R_j(b).
    template<coordinate Integer>
    [[nodiscard]] constexpr quadruple_of<Integer> reflected(quadruple_of<Integer> b, int j)
    {
        b[j] = reflected_coordinate(b, sum(b), j);
        return b;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_QUADRUPLE_HPP
