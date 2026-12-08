#ifndef DESCARTES_TEST_INPUTS_HPP
#define DESCARTES_TEST_INPUTS_HPP

#include "descartes_orbit_ball/exact_quadruple.hpp"

#include "oracle.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace descartes_test
{
    struct input
    {
        std::string name;
        descartes_orbit_ball::exact_quadruple b0;
        std::size_t radius;
        std::optional<std::size_t> special_layer;
        int fixed_labels;
    };

    // Expected l_* and omega follow from lemma 11 of test_generation and from walking away
    // from the root by hand: (-1,2,2,3) -R0-> (15,2,2,3) -R1-> (15,38,2,3) -R2-> (15,38,110,3),
    // (0,0,1,1) -R0-> (4,0,1,1) -R1-> (4,12,1,1), (-3,5,8,8) -R0-> (45,5,8,8).
    [[nodiscard]] inline std::vector<input> inputs()
    {
        return {
            {"(-1,2,2,3)", exact(-1, 2, 2, 3), 5, 0, 1},
            {"(0,0,1,1)", exact(0, 0, 1, 1), 5, 0, 2},
            {"(-3,5,8,8)", exact(-3, 5, 8, 8), 5, std::nullopt, 0},
            {"(15,38,110,3)", exact(15, 38, 110, 3), 6, 3, 1},
            {"-2 (110,15,3,38)", exact(-220, -30, -6, -76), 6, 3, 1},
            {"(4,12,1,1)", exact(4, 12, 1, 1), 5, 2, 2},
            {"(45,5,8,8)", exact(45, 5, 8, 8), 5, std::nullopt, 0},
            {"2^62 (-3,5,8,8)", descartes_orbit_ball::scaled(exact(-3, 5, 8, 8), descartes_orbit_ball::big_integer{1} << 62), 4,
                std::nullopt, 0},
            {"(15,38,110,3), d = 2", exact(15, 38, 110, 3), 2, std::nullopt, 0},
        };
    }
} // namespace descartes_test

#endif // DESCARTES_TEST_INPUTS_HPP
