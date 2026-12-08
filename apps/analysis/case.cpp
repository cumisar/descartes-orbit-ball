#include "analysis/case.hpp"
#include "analysis/output.hpp"
#include "input.hpp"

#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <array>
#include <functional>

namespace descartes_apps::analysis
{
    case_layout read_case(const std::filesystem::path& path)
    {
        const ball::problem_input input = load_input(path);
        return ball::with_width(input.words(), [input = std::cref(input)]<int W>() {
            const auto& example = input.get();
            const auto root = *ball::encoded<W>(example.root);
            const bool zero = root == ball::quadruple<W>{};
            const std::size_t radius = zero ? 0 : example.radius;
            return case_layout{example.radius, W, zero, {radius, ball::descent(root, radius)}, root_text(example.root)};
        });
    }

    descartes_orbit_ball::memory_counts<std::string> memory_bytes_of(const ball::ball_layout& layout, int words, ball::result_kind kind)
    {
        const auto counts = ball::detail::memory_totals(layout, words, kind, [](std::size_t count) {
            return ball::big_integer::from_words(std::array{static_cast<ball::word>(count)}, false);
        });
        const ball::big_integer bytes_per_word{sizeof(ball::word)};
        return {(counts.device_live * bytes_per_word).to_string(), (counts.device_reserved * bytes_per_word).to_string(),
            (counts.host_result * bytes_per_word).to_string()};
    }
}
