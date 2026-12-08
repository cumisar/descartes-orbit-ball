#ifndef DESCARTES_ORBIT_BALL_RECORDS_HPP
#define DESCARTES_ORBIT_BALL_RECORDS_HPP

#include "descartes_orbit_ball/fixed_integer.hpp"

#include <type_traits>

namespace descartes_orbit_ball
{
    // What a result holds: the records N_i, or the deltas delta_i.
    enum class result_kind : word
    {
        RECORDS = 0,
        DELTAS = 1,
    };

    // The word of a field that the root does not have (section A1).
    inline constexpr word ABSENT = ~word{0};

    // The label word of the root. It is the root's excluded label e_0 = 4 (section M2),
    // so the excluded label of every record is its label word.
    inline constexpr word ROOT_LABEL = 4;

    // A record N_i = (c_i, l_i, p_i, j_i) (section M2) in 4W + 3 words (section A1).
    template<int W>
    struct [[nodiscard]] record
    {
        quadruple<W> coordinates;
        word distance;
        word parent;
        word label;

        [[nodiscard]] constexpr bool operator==(const record& other) const = default;
    };

    // A quadruple with its excluded label: what a kernel reads from a record of the
    // current layer, and what the one-coordinate programs keep (section A3).
    template<int W>
    struct [[nodiscard]] labelled_quadruple
    {
        quadruple<W> coordinates;
        word excluded_label;

        [[nodiscard]] constexpr bool operator==(const labelled_quadruple& other) const = default;
    };

    template<int W>
    constexpr record<W> root_record(const quadruple<W>& b0) noexcept
    {
        return {b0, 0, ABSENT, ROOT_LABEL};
    }

    template<int W>
    constexpr labelled_quadruple<W> labelled(const record<W>& entry) noexcept
    {
        return {entry.coordinates, entry.label};
    }

    static_assert(sizeof(record<1>) == 7 * sizeof(word) && std::is_trivially_copyable_v<record<1>>);
    static_assert(sizeof(record<MAX_WORDS>) == (4 * MAX_WORDS + 3) * sizeof(word));
    static_assert(sizeof(labelled_quadruple<1>) == 5 * sizeof(word));
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_RECORDS_HPP
