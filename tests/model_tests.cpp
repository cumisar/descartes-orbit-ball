#include "analysis/calibration.hpp"
#include "analysis/time_model.hpp"
#include "harness.hpp"

#include <cmath>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::registration;

    const registration calibration_input{"calibration rejects nonpositive or nonfinite rates", [](checks& check) {
        for (const auto* text : {"0", "-1", "nan", "inf", "1garbage"})
            check.throws<std::invalid_argument>([=] { (void)descartes_apps::positive_number(text); });
        check.equal(descartes_apps::positive_number("0.125"), 0.125);
        check.equal(descartes_apps::median({4, 1, 3, 2}), 2.5);
        check.equal(descartes_apps::csv_fields("a,\"b,c\",\"d\"\"e\"")[1], std::string{"b,c"});
    }};

    const registration analytical_counts{"one-layer model evaluates explicit word counts and bounds", [](checks& check) {
        const ball::quadruple<1> b0{ball::fixed_integer<1>::of(-3), ball::fixed_integer<1>::of(5),
            ball::fixed_integer<1>::of(8), ball::fixed_integer<1>::of(8)};
        const ball::ball_layout layout{1, ball::descent(b0, 1)};
        check.equal(layout.entries(), std::size_t{5});
        check.equal(ball::sequential_steps(layout, 1, ball::result_kind::RECORDS), std::size_t{54});
        const ball::cpu_rates cpu{1};
        const ball::device_rates device{100, 10, 1000, 0.1, 0.01, 1000, 32};
        const auto bounds = ball::gpu_bounds(layout, 1, ball::result_kind::RECORDS, cpu, device);
        check.require(bounds.has_value(), "a nontrivial ball has model bounds");
        check.expect(std::abs(bounds->lower_seconds - 1.012) < 1e-10, "lower = 0.412 + max(0.28, 0.6, 0.384)");
        check.expect(std::abs(bounds->upper_seconds - 45.268) < 1e-10, "upper includes CPU, launches, transfers and subgroup work");
        check.expect(bounds->lower_seconds <= bounds->upper_seconds, "bounds ordered");
        check.expect(!ball::gpu_bounds(ball::ball_layout{0, ball::descent(b0, 0)}, 1,
            ball::result_kind::RECORDS, cpu, device), "d=0 is outside theorem A4");
        const ball::ball_layout huge{ball::MAX_RADIUS, ball::descent(b0, ball::MAX_RADIUS)};
        const double large = ball::sequential_steps(huge, 32, ball::result_kind::RECORDS);
        check.expect(large > static_cast<double>(std::numeric_limits<std::size_t>::max()), "model word counts do not wrap at size_t");
    }};
}
