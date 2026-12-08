#include "analysis/case.hpp"
#include "analysis/calibration.hpp"
#include "analysis/tables.hpp"
#include "analysis/time_model.hpp"
#include "benchmark/plan.hpp"
#include "csv.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <tuple>

namespace descartes_apps::analysis
{
    namespace ball = descartes_orbit_ball;

    namespace
    {
        struct configuration_shape
        {
            std::size_t radius;
            std::size_t entries;
            int words;
            std::size_t balance;

            bool operator==(const configuration_shape&) const = default;
        };

        [[nodiscard]] std::optional<ball::time_bounds> predict(const case_layout& input, std::string_view backend,
            ball::result_kind kind, std::size_t ranks, std::size_t balance, ball::cpu_rates cpu, const calibration_rates& rates)
        {
            if (backend == "sequential")
            {
                const double estimate = ball::sequential_seconds(input.layers, input.words, kind, cpu);
                return ball::time_bounds{estimate, estimate, 1};
            }
            if ((backend != "cuda" && backend != "cuda_mpi") || !rates.contains({0, "device_steps_per_second"}) || input.zero)
                return std::nullopt;

            const double subgroup = rates.at({0, "subgroup_size"});
            if (subgroup < 1 || subgroup > 1024 || std::floor(subgroup) != subgroup)
                throw std::invalid_argument{"invalid GPU subgroup size"};
            const ball::device_rates gpu{rates.at({0, "device_steps_per_second"}), rates.at({0, "chain_steps_per_second"}),
                rates.at({0, "memory_bytes_per_second"}), rates.at({0, "launch_seconds"}), rates.at({0, "transfer_latency_seconds"}),
                rates.at({0, "transfer_bytes_per_second"}), static_cast<std::size_t>(subgroup)};
            if (backend == "cuda")
                return ball::gpu_bounds(input.layers, input.words, kind, cpu, gpu);

            if (!rates.contains({ranks, "network_latency_seconds"})
                || (ranks != 1 && !rates.contains({ranks, "network_bytes_per_second"})))
                return std::nullopt;
            const double latency = rates.at({ranks, "network_latency_seconds"});
            const double bandwidth = ranks == 1 ? std::numeric_limits<double>::infinity() : rates.at({ranks, "network_bytes_per_second"});
            return ball::distributed_bounds(input.layers, input.words, kind, {ranks, balance}, cpu, gpu, {latency, bandwidth});
        }

        [[nodiscard]] const case_layout& find_case(std::map<std::string, case_layout>& cases, const benchmark_plan& plan,
            const std::string& name)
        {
            if (const auto known = cases.find(name); known != cases.end())
                return known->second;
            const auto found = std::ranges::find(plan.inputs, name, &benchmark_input::name);
            if (found == plan.inputs.end())
                throw std::invalid_argument{"case not in the plan: " + name};
            return cases.emplace(name, read_case(found->file)).first->second;
        }
    }

    void write_predictions(const std::filesystem::path& plan_file, const std::filesystem::path& calibration,
        const std::filesystem::path& results, const std::filesystem::path& directory)
    {
        const benchmark_plan plan = load_plan(std::filesystem::absolute(plan_file));
        const calibration_rates rates = read_calibration(calibration);
        const auto rows = read_csv(results / "samples.csv");
        const ball::cpu_rates cpu{rates.at({0, "cpu_step_seconds"})};
        // Buffer the table until every measured configuration has been validated.
        std::string text = "case,backend,output,ranks,lower_seconds,upper_seconds,predicted_seconds,speedup_cap,model\n";
        using identity = std::tuple<std::string, std::string, std::string, std::size_t>;
        std::map<identity, configuration_shape> seen;
        std::map<std::string, case_layout> cases;
        std::size_t written = 0, missing = 0;
        std::ranges::for_each(rows, [plan = std::cref(plan), rates = std::cref(rates), cases = std::ref(cases), seen = std::ref(seen),
                                    text = std::ref(text), written = std::ref(written), missing = std::ref(missing), cpu = cpu](const csv_row& row) {
            const auto& name = row.at("case");
            const auto& backend = row.at("backend");
            const auto& output = row.at("output");
            const auto ranks = parsed<std::size_t>(row.at("ranks"), "ranks");
            const configuration_shape shape{parsed<std::size_t>(row.at("radius"), "radius"),
                parsed<std::size_t>(row.at("entries"), "entries"), parsed<int>(row.at("words"), "words"),
                backend == "cuda_mpi" ? parsed<std::size_t>(row.at("balance"), "balance") : 1};
            const auto [prior, inserted] = seen.get().try_emplace(identity{name, backend, output, ranks}, shape);
            if (prior->second != shape)
                throw std::invalid_argument{"inconsistent analytical inputs for case " + name};
            if (!inserted)
                return;

            const auto& input = find_case(cases.get(), plan.get(), name);
            if (input.radius != shape.radius || input.words != shape.words || input.layers.entries() != shape.entries)
                throw std::invalid_argument{"input differs from the measured case: " + name};
            if (output != "full" && output != "coordinate")
                throw std::invalid_argument{"unknown output representation"};
            const auto kind = output == "full" ? ball::result_kind::RECORDS : ball::result_kind::DELTAS;
            const auto bounds = predict(input, backend, kind, ranks, shape.balance, cpu, rates.get());
            if (!bounds)
            {
                ++missing.get();
                return;
            }
            if (!std::isfinite(bounds->upper_seconds) || bounds->lower_seconds > bounds->upper_seconds)
                throw std::invalid_argument{"inconsistent predicted bounds"};
            text.get() += std::format("{},{},{},{},{:.17g},{:.17g},{:.17g},{:.17g},{}\n", csv_quoted(name), backend, output, ranks,
                bounds->lower_seconds, bounds->upper_seconds, bounds->upper_seconds, bounds->speedup_cap,
                backend == "sequential" ? "constant-word-step" : "conditional-A1-A4-A7");
            ++written.get();
        });

        std::filesystem::create_directories(directory);
        std::ofstream out{directory / "analytical.csv"};
        out << text;
        out.close();
        if (!out)
            throw std::runtime_error{"cannot write analytical.csv"};
        std::println("analytical={} rows={} missing={}", (directory / "analytical.csv").string(), written, missing);
    }
}
