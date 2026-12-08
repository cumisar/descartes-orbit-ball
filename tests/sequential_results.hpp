#ifndef DESCARTES_TEST_SEQUENTIAL_RESULTS_HPP
#define DESCARTES_TEST_SEQUENTIAL_RESULTS_HPP

#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"

#include "inputs.hpp"
#include "oracle.hpp"

#include <cstddef>
#include <iterator>
#include <vector>

// The results of the sequential programs, as the other programs' tests expect them.
namespace descartes_test
{
    // The sequential records in storage of exactly m records.
    template<int W>
    [[nodiscard]] std::vector<descartes_orbit_ball::record<W>> sequential_records(
        const descartes_orbit_ball::quadruple<W>& b0, std::size_t radius)
    {
        std::vector<descartes_orbit_ball::record<W>> records(descartes_orbit_ball::entries_of(b0, radius));
        const std::random_access_iterator auto last = descartes_orbit_ball::build_ball(b0, radius, records);
        records.erase(last, records.end());
        return records;
    }

    // delta_1, ..., delta_{m-1} from the one-coordinate program.
    template<int W>
    [[nodiscard]] std::vector<descartes_orbit_ball::fixed_integer<W>> sequential_deltas(
        const descartes_orbit_ball::quadruple<W>& b0, std::size_t radius)
    {
        std::vector<descartes_orbit_ball::fixed_integer<W>> deltas;
        descartes_orbit_ball::build_coordinate_ball(b0, radius, std::back_inserter(deltas));
        return deltas;
    }

    // The test inputs with the zero orbit and a ball of radius 0.
    [[nodiscard]] inline std::vector<input> with_zero_orbit()
    {
        std::vector<input> all = inputs();
        all.push_back({"(0,0,0,0)", exact(0, 0, 0, 0), 4, std::nullopt, 0});
        all.push_back({"(-1,2,2,3), d = 0", exact(-1, 2, 2, 3), 0, std::nullopt, 0});
        return all;
    }
} // namespace descartes_test

#endif // DESCARTES_TEST_SEQUENTIAL_RESULTS_HPP
