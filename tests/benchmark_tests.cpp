#include "benchmark/plan.hpp"
#include "measurement/sampler.hpp"

#include "harness.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <latch>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using descartes_apps::benchmark_plan;
    using descartes_apps::configuration;
    using descartes_test::checks;
    using descartes_test::registration;

    [[nodiscard]] benchmark_plan plan_of(const std::string& text)
    {
        std::istringstream in{text};
        return descartes_apps::read_plan(in, "/plans");
    }

    const registration plan_pairs_every_run_with_every_input{"without pair lines every run meets every input, strong", [](checks& check) {
        const benchmark_plan plan = plan_of("blocks 3 # three collections\nseed 7\nsamples 5\nwarmup 1\n"
                                            "input d14 inputs/d14.txt\ninput d16 /data/d16.txt\n"
                                            "run sequential descartes_sequential\nrun cuda_mpi_4 mpiexec -n 4 descartes_cuda_mpi --gather\n");
        check.equal(plan.blocks, std::size_t{3});
        check.equal(plan.samples, std::size_t{5});
        check.equal(plan.warmup, std::size_t{1});
        check.equal(plan.inputs[0].file.string(), std::string{"/plans/inputs/d14.txt"});
        check.equal(plan.inputs[1].file.string(), std::string{"/data/d16.txt"});
        check.expect(plan.runs[1].command == std::vector<std::string>{"mpiexec", "-n", "4", "descartes_cuda_mpi", "--gather"}, "the launcher kept");
        check.equal(plan.configurations.size(), std::size_t{4});
        check.expect(std::ranges::all_of(plan.configurations, [](const configuration& chosen) { return chosen.study == "strong"; }), "strong");
    }};

    const registration pair_lines_choose_the_configurations{"pair lines are the only configurations", [](checks& check) {
        const benchmark_plan plan = plan_of("input d16 a.txt\ninput d17 b.txt\nrun mpi_1 x\nrun mpi_3 y\npair mpi_1 d16 weak\npair mpi_3 d17 weak\n");
        check.equal(plan.configurations.size(), std::size_t{2});
        check.equal(plan.configurations[1].run, std::size_t{1});
        check.equal(plan.configurations[1].input, std::size_t{1});
        check.equal(plan.configurations[1].study, std::string{"weak"});
    }};

    const registration blocks_are_shuffled_reproducibly{"each block is a permutation of the configurations, the same for a seed", [](checks& check) {
        const benchmark_plan plan = plan_of("blocks 2\ninput a 1\ninput b 2\ninput c 3\nrun x p\nrun y q\nrun z r\n");
        const std::invocable<const std::vector<configuration>&> auto keys = [](const std::vector<configuration>& order) {
            std::vector<std::size_t> numbered = order | std::views::transform([](const configuration& chosen) { return 10 * chosen.run + chosen.input; })
                | std::ranges::to<std::vector>();
            return numbered;
        };
        std::vector<std::size_t> first = keys(plan.block_order(0));
        std::vector<std::size_t> all = keys(plan.configurations);
        check.expect(std::ranges::is_permutation(first, all), "a permutation");
        check.expect(keys(plan.block_order(0)) == first, "the same order again");
        const auto second = keys(plan.block_order(1));
        check.expect(std::ranges::is_permutation(second, all), "the second block is also a permutation");
        check.expect(keys(plan.block_order(1)) == second, "the second block replays");
    }};

    const registration bad_plans_are_refused{"unknown directives, repeated names and empty plans are refused", [](checks& check) {
        const std::array<std::string, 8> plans{
            "input a 1\nrun x p\nrepeat 3\n",
            "input a 1\ninput a 2\nrun x p\n",
            "input a 1\nrun x p\npair y a strong\n",
            "run x p\n",
            "input a 1\nrun x p\nsamples 0\n",
            "input a 1\nrun x p\nblocks -1\n",
            "input a 1\nrun x p\nsamples 3junk\n",
            "input a 1\nrun x p\npair x a strong\npair x a strong\n",
        };
        std::ranges::for_each(plans, [check = std::ref(check)](const std::string& text) {
            check.get().throws<std::invalid_argument>([text = std::cref(text)] { (void)plan_of(text.get()); });
        });
    }};

    const registration process_resources_are_sampled{"usage sampling records process resources without a device", [](checks& check) {
        std::latch observed{1};
        descartes_apps::usage_sampler sampler{
            [observed = std::ref(observed)]() -> std::optional<descartes_apps::device_usage> {
                observed.get().count_down();
                return std::nullopt;
            },
            std::chrono::milliseconds{0}, std::size_t{1}};
        observed.wait();
        const std::span<const descartes_apps::usage_sample> trace = sampler.finish();
        check.require(trace.size() == 1, "the sampler completes one observation");
        const auto& sample = trace.front();
        check.expect(std::isfinite(sample.cpu_busy_cores) && sample.cpu_busy_cores >= 0, "nonnegative process CPU load");
        check.expect(std::isfinite(sample.rss_mib) && sample.rss_mib > 0, "current resident memory is available");
        check.expect(std::isnan(sample.device_busy_percent) && std::isnan(sample.device_memory_mib), "device data stay unavailable");
    }};
} // namespace
