// descartes_verify: checks a result file against its input (theorems 6 and 7 of test_generation)
// and, on request, the input against its generator (theorem 5).
#include "input.hpp"
#include "result_options.hpp"
#include "command_line.hpp"

#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/input_check.hpp"
#include "descartes_orbit_ball/input_file.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/verification.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_apps::command_line;
    using descartes_apps::option;

    constexpr std::array<option, 5> OPTIONS{{
        {"input", true, "the input file the result was built from"},
        {"records", true, "the result file, or FILE for the files FILE.0, ..., FILE.(P-1) of a distributed result"},
        {"result", true, "full: the file holds records (default); coordinate: it holds the deltas"},
        {"check-input", false, "also check the input against its generator line (check_input)"},
        {"help", false, "print this text"},
    }};

    [[nodiscard]] constexpr std::string_view name_of(ball::input_verdict answer) noexcept
    {
        switch (answer)
        {
        case ball::input_verdict::ACCEPTED:
            return "accepted";
        case ball::input_verdict::INVALID_PARAMETERS:
            return "rejected: the generator's parameters (step 1)";
        case ball::input_verdict::NOT_DESCARTES:
            return "rejected: not a nonzero Descartes quadruple (step 2)";
        case ball::input_verdict::WRONG_SCALE:
            return "rejected: the scale k (step 4)";
        case ball::input_verdict::WRONG_ROOT:
            return "rejected: the root quadruple v (step 5)";
        case ball::input_verdict::WRONG_WALK:
            return "rejected: the walk or the fixed labels (step 6)";
        }
        return "rejected";
    }

    int verify(const command_line& options)
    {
        if (!options.has("check-input") && !options.has("records"))
            throw std::invalid_argument{"request --check-input, --records, or both"};
        const auto input = descartes_apps::read_input_file(options.get<std::string>("input"));
        int status = 0;
        if (options.has("check-input"))
        {
            if (!input.generation)
                throw std::invalid_argument{"--check-input: the input has no generator line"};
            const ball::generation_record& made = *input.generation;
            const ball::input_verdict answer = ball::check_input(input.root, made.packing_bound, made.fixed_label_counts, made.steps,
                made.scale, made.chosen_root, made.chosen_fixed_labels);
            std::println("input={}", name_of(answer));
            status = answer == ball::input_verdict::ACCEPTED ? 0 : 1;
        }
        if (const std::optional<std::string> records = options.find<std::string>("records"))
        {
            if (ball::form(input.root).sign() != 0)
            {
                if (status != 0)
                    return status;
                throw std::invalid_argument{"the root does not satisfy the Descartes equation"};
            }
            const descartes_apps::result_form form = descartes_apps::result_form_of(options);
            const ball::verdict answer = ball::with_width(input.words(), [input = std::cref(input), path = std::cref(*records), form = form]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(input.get().root);
                const std::size_t radius = input.get().radius;
                return form == descartes_apps::result_form::FULL
                    ? ball::verify(b0, radius, ball::read_result<ball::record<W>, W>(path.get(), b0, radius, ball::result_kind::RECORDS))
                    : ball::verify_one(b0, radius, ball::read_result<ball::fixed_integer<W>, W>(path.get(), b0, radius, ball::result_kind::DELTAS));
            });
            std::println("result={}", descartes_apps::name_of(answer));
            status = std::max(status, answer == ball::verdict::ACCEPTED ? 0 : 1);
        }
        return status;
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        const command_line options{std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, OPTIONS};
        if (options.has("help"))
        {
            std::print("{}", descartes_apps::usage("descartes_verify", OPTIONS));
            return 0;
        }
        return verify(options);
    }
    catch (const std::exception& error)
    {
        std::println(stderr, "descartes_verify: {}", error.what());
        return 2;
    }
}
