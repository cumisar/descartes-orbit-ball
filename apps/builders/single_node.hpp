#ifndef DESCARTES_APPS_SINGLE_NODE_HPP
#define DESCARTES_APPS_SINGLE_NODE_HPP

#include "builders/common.hpp"
#include "command_line.hpp"
#include "measurement/tables.hpp"
#include "measurement/sampler.hpp"

#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/input_file.hpp"
#include "descartes_orbit_ball/phases.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/verification.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The builder programs of one node: the sequential program (section M5) and the GPU program
// (section M7), each with both results, built --warmup + --samples times and timed.
namespace descartes_apps
{
    // The sequential programs of section M5 and of the one-coordinate lemma (section A3).
    class sequential_builder
    {
    public:
        static constexpr bool TIMES_PHASES = false;

        [[nodiscard]] std::string_view backend() const noexcept { return "sequential"; }

        [[nodiscard]] std::pmr::memory_resource& host_memory() & noexcept { return *std::pmr::new_delete_resource(); }

        [[nodiscard]] no_device usage_probe() const noexcept { return {}; }

        template<int W>
        void records(const ball::quadruple<W>& b0, std::size_t radius, std::span<ball::record<W>> into, ball::phase_times&)
        {
            ball::build_ball(b0, radius, into);
        }

        template<int W, std::output_iterator<const ball::fixed_integer<W>&> Out>
        Out deltas(const ball::quadruple<W>& b0, std::size_t radius, Out out, ball::phase_times&)
        {
            return ball::build_coordinate_ball(b0, radius, std::move(out));
        }
    };

    // The programs for a device of sections M7 and A3.3, its kernels and transfers timed.
    template<typename Device>
    class device_builder
    {
    private:
        Device device_;
        std::string_view backend_;

    public:
        static constexpr bool TIMES_PHASES = true;

        device_builder(Device device, std::string_view backend) : device_{std::move(device)}, backend_{backend} {}

        [[nodiscard]] std::string_view backend() const noexcept { return backend_; }

        [[nodiscard]] std::pmr::memory_resource& host_memory() & { return host_memory_of(device_); }

        [[nodiscard]] auto usage_probe() const noexcept { return usage_probe_of(device_); }

        template<int W>
        void records(const ball::quadruple<W>& b0, std::size_t radius, std::span<ball::record<W>> into, ball::phase_times& phases)
        {
            ball::timed_device timed{device_, phases};
            ball::build_ball_on(timed, b0, radius, into);
        }

        template<int W, std::output_iterator<const ball::fixed_integer<W>&> Out>
        Out deltas(const ball::quadruple<W>& b0, std::size_t radius, Out out, ball::phase_times& phases)
        {
            ball::timed_device timed{device_, phases};
            return ball::build_coordinate_ball_on(timed, b0, radius, std::move(out));
        }
    };

    // Builds the ball with W-word coordinates --warmup + --samples times, the storage allocated
    // once and only the builds timed; verifies each build unless told not to, writes the last one
    // when asked and appends the samples to the tables of --results.
    template<int W, typename Value, typename Builder>
    int build_with(Builder& builder, const ball::problem_input& input, const command_line& options)
    {
        constexpr bool FULL = std::same_as<Value, ball::record<W>>;
        const ball::quadruple<W> b0 = *ball::encoded<W>(input.root);
        const std::size_t radius = input.radius;
        const result_form form = FULL ? result_form::FULL : result_form::COORDINATE;
        const std::size_t samples = options.get_or<std::size_t>("samples", 1);
        const std::size_t warmup = options.get_or<std::size_t>("warmup", 0);
        const std::optional<std::string> results = options.find<std::string>("results");
        if (samples == 0)
            throw std::invalid_argument{"--samples must be positive"};
        if (warmup > std::numeric_limits<std::size_t>::max() - samples)
            throw std::length_error{"too many benchmark rounds"};
        const std::size_t entries = ball::entries_of(b0, radius);
        std::pmr::vector<Value> built(&builder.host_memory());
        if constexpr (FULL)
            built.resize(entries);
        else
            built.reserve(entries - 1);
        std::vector<timed_sample> timed;
        timed.reserve(samples);
        std::optional<ball::verdict> answer;
        const bool verifying = !options.has("skip-verification");
        std::optional<usage_sampler<decltype(builder.usage_probe())>> sampler;
        if (results)
            sampler.emplace(builder.usage_probe(), USAGE_PERIOD, USAGE_CAPACITY);
        std::ranges::for_each(std::views::iota(std::size_t{0}, warmup + samples),
            [builder = std::ref(builder), b0 = std::cref(b0), radius = radius, built = std::ref(built), timed = std::ref(timed),
             answer = std::ref(answer), warmup = warmup, verifying = verifying](std::size_t round) {
                ball::phase_times phases;
                auto& output = built.get();
                if constexpr (!FULL)
                    output.clear();
                const auto start = std::chrono::steady_clock::now();
                if constexpr (FULL)
                    builder.get().template records<W>(b0.get(), radius, output, phases);
                else
                    builder.get().template deltas<W>(b0.get(), radius, std::back_inserter(output), phases);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                if (round >= warmup)
                {
                    timed.get().push_back(sample_of(elapsed, phases));
                    std::println("sample={} seconds={:.9f}", round - warmup, seconds_of(elapsed));
                }
                if (verifying && answer.get() != ball::verdict::REJECTED)
                    answer.get() = verified(b0.get(), radius, output);
            });
        if (const std::optional<std::string> records_path = options.find<std::string>("records"))
            ball::write_result(*records_path, header_of(W, form, radius), std::span<const Value>{built});
        if (results)
        {
            const std::span<const usage_sample> trace = sampler->finish();
            const run_identity run = identity_of(options, builder.backend(), 1);
            std::filesystem::create_directories(*results);
            write_samples(*results, run, facts_of(input, entries, candidates_of(b0, radius)), timed, Builder::TIMES_PHASES, false);
            const std::vector<double> seconds = timed | std::views::transform(&timed_sample::seconds) | std::ranges::to<std::vector>();
            write_process_times(*results, run, seconds);
            const std::array<std::span<const usage_sample>, 1> traces{trace};
            write_usage(*results, run, traces);
        }
        std::println("result={} entries={} words={} samples={} verification={}", name_of(form), entries, W, samples,
            answer ? name_of(*answer) : "skipped");
        return answer == ball::verdict::REJECTED ? 1 : 0;
    }

    // The main function of a single-node builder: make_builder(options) gives the builder.
    template<typename MakeBuilder>
        requires std::invocable<MakeBuilder&, const command_line&>
    int run_single_node(std::string_view program, std::span<char* const> arguments, std::span<const option> known,
        MakeBuilder make_builder)
    {
        try
        {
            const command_line options{arguments, known};
            if (options.has("help"))
            {
                std::print("{}", usage(program, known));
                return 0;
            }
            const ball::problem_input input = load_input(options.get<std::string>("input"));
            std::invoke_result_t<MakeBuilder&, const command_line&> builder = std::invoke(make_builder, options);
            const result_form form = result_form_of(options);
            return ball::with_width(input.words(), [builder = std::ref(builder), input = std::cref(input), options = std::cref(options),
                                                       form = form]<int W>() {
                return form == result_form::FULL ? build_with<W, ball::record<W>>(builder.get(), input.get(), options.get())
                                                 : build_with<W, ball::fixed_integer<W>>(builder.get(), input.get(), options.get());
            });
        }
        catch (const std::exception& error)
        {
            std::println(stderr, "{}: {}", program, error.what());
            return 2;
        }
    }
} // namespace descartes_apps

#endif // DESCARTES_APPS_SINGLE_NODE_HPP
