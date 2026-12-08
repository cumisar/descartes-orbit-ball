#ifndef DESCARTES_APPS_MEASUREMENT_HPP
#define DESCARTES_APPS_MEASUREMENT_HPP

#include "../../include/descartes_orbit_ball/macos_compat.hpp"
#include "csv.hpp"
#include "input.hpp"
#include "result_options.hpp"
#include "command_line.hpp"
#include "measurement/sampler.hpp"

#include "descartes_orbit_ball/input_file.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/phases.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

// The measured samples of a builder run as rows of the tables the plotter reads
// (benchmarks/plots.md): samples.csv, process-times.csv and usage.csv in one results directory.
namespace descartes_apps
{
    inline constexpr option CASE_OPTION{"case", true, "the name of the input in the measurement tables (default: the input file's stem)"};
    inline constexpr option STUDY_OPTION{"study", true, "the study of the run, as strong or weak (default strong)"};
    inline constexpr option BLOCK_OPTION{"block", true, "the block of the collection this run belongs to (default 0)"};
    inline constexpr option SAMPLES_OPTION{"samples", true, "timed builds of the ball (default 1)"};
    inline constexpr option WARMUP_OPTION{"warmup", true, "untimed builds before them (default 0)"};
    inline constexpr option RESULTS_OPTION{"results", true, "append the samples to the tables in this directory"};

    // What identifies a run in the tables.
    struct run_identity
    {
        std::string case_name;
        std::string study;
        std::string backend;
        result_form form;
        std::size_t ranks;
        std::size_t block;
        std::size_t balance = 2;
    };

    [[nodiscard]] inline run_identity identity_of(const command_line& options, std::string_view backend, std::size_t ranks)
    {
        return {options.get_or<std::string>("case", std::filesystem::path{options.get<std::string>("input")}.stem().string()),
            options.get_or<std::string>("study", "strong"), std::string{backend}, result_form_of(options), ranks,
            options.get_or<std::size_t>("block", 0), options.get_or<std::size_t>("balance", 2)};
    }

    // The facts of the input the plots group by.
    struct input_facts
    {
        std::size_t radius;
        std::size_t entries;
        int words;
        std::size_t candidates;
        std::string family;
        std::string seed;
        std::string steps;
        std::string scale;
    };

    // C = sum of h_l |L_l| over l < d (lemma on the number of candidates, section A1); none for
    // the zero orbit, whose ball is its root.
    template<int W>
    [[nodiscard]] std::size_t candidates_of(const ball::quadruple<W>& b0, std::size_t radius)
    {
        if (b0 == ball::quadruple<W>{})
            return 0;
        const ball::ball_layout layout{radius, ball::descent(b0, radius)};
        return std::ranges::fold_left(std::views::iota(std::size_t{0}, radius)
                | std::views::transform([layout = std::cref(layout)](std::size_t layer) { return layout.get().candidates(layer); }),
            std::size_t{0}, std::plus<>{});
    }

    [[nodiscard]] inline input_facts facts_of(const ball::problem_input& input, std::size_t entries, std::size_t candidates)
    {
        const std::optional<ball::generation_record>& made = input.generation;
        return {input.radius, entries, input.words(), candidates, made ? "generated" : "control",
            made ? std::to_string(made->seed) : "", made ? std::to_string(made->steps) : "", made ? made->scale.to_string() : ""};
    }

    // One timed build: its whole time and where it went.
    struct timed_sample
    {
        double seconds;
        double kernel_seconds;
        double transfer_seconds;
        double network_seconds;
        double gather_seconds;
    };

    // A table opened for appending; the header is written when the file is new.
    class table_file
    {
    private:
        std::ofstream out_;

    public:
        table_file(const std::filesystem::path& path, std::string_view header)
        {
            const bool fresh = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
            out_.open(path, std::ios::app);
            if (!out_)
                throw std::runtime_error{"cannot append to " + path.string()};
            out_.exceptions(std::ios::badbit | std::ios::failbit);
            if (fresh)
                descartes_compat::println(out_, "{}", header);
        }

        template<typename... Values>
        void row(std::format_string<Values...> format, Values&&... values)
        {
            descartes_compat::println(out_, format, std::forward<Values>(values)...);
        }

        void close() { out_.close(); }
    };

    // An empty field for a value that was not measured.
    [[nodiscard]] inline std::string field(double value)
    {
        return std::isnan(value) ? std::string{} : std::format("{:.9g}", value);
    }

    [[nodiscard]] inline std::string field(std::optional<double> value)
    {
        return value ? field(*value) : std::string{};
    }

    // Appends the samples of a run to samples.csv. The phases are given for device programs only:
    // host preparation is the rest of the timed region (plot R6).
    inline void write_samples(const std::filesystem::path& directory, const run_identity& run, const input_facts& facts,
        std::span<const timed_sample> samples, bool timed_phases, bool distributed)
    {
        table_file table{directory / "samples.csv",
            "case,study,backend,output,ranks,block,sample,radius,entries,words,candidates,family,seed,walk_steps,scale,seconds,"
            "prepare_seconds,kernel_seconds,transfer_seconds,network_seconds,gather_seconds,balance"};
        std::ranges::for_each(descartes_compat::enumerate(samples),
            [table = std::ref(table), run = std::cref(run), facts = std::cref(facts),
             case_name = csv_quoted(run.case_name), study = csv_quoted(run.study), timed_phases = timed_phases, distributed = distributed](const auto& numbered) {
            const auto& [index, sample] = numbered;
            const auto& identity = run.get();
            const auto& input = facts.get();
            const double prepare = sample.seconds - sample.kernel_seconds - sample.transfer_seconds - sample.network_seconds;
            table.get().row("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}", case_name, study,
                identity.backend, name_of(identity.form), identity.ranks, identity.block, index, input.radius, input.entries, input.words, input.candidates,
                input.family, input.seed, input.steps, input.scale, field(sample.seconds), timed_phases ? field(prepare) : "",
                timed_phases ? field(sample.kernel_seconds) : "", timed_phases ? field(sample.transfer_seconds) : "",
                distributed ? field(sample.network_seconds) : "", distributed ? field(sample.gather_seconds) : "", identity.balance);
        });
        table.close();
    }

    // times[s * P + r] is process r's time in sample s (R7).
    inline void write_process_times(const std::filesystem::path& directory, const run_identity& run, std::span<const double> times)
    {
        table_file table{directory / "process-times.csv", "case,backend,output,ranks,block,sample,rank,seconds"};
        std::ranges::for_each(descartes_compat::enumerate(times),
            [table = std::ref(table), run = std::cref(run), case_name = csv_quoted(run.case_name)](const auto& numbered) {
            const auto& [index, seconds] = numbered;
            const auto& identity = run.get();
            const auto position = static_cast<std::size_t>(index);
            table.get().row("{},{},{},{},{},{},{},{}", case_name, identity.backend, name_of(identity.form), identity.ranks,
                identity.block, position / identity.ranks, position % identity.ranks, field(seconds));
        });
        table.close();
    }

    // traces[r] is process r's trace (W7 and R7).
    inline void write_usage(const std::filesystem::path& directory, const run_identity& run, std::span<const std::span<const usage_sample>> traces)
    {
        table_file table{directory / "usage.csv",
            "case,backend,output,ranks,block,rank,elapsed_seconds,cpu_busy_cores,rss_mib,gpu_busy_percent,"
            "device_memory_mib,network_sent_bytes_per_second,network_received_bytes_per_second"};
        std::ranges::for_each(descartes_compat::enumerate(traces), [table = std::ref(table), run = std::cref(run), case_name = csv_quoted(run.case_name)](const auto& numbered) {
            const auto& [rank, trace] = numbered;
            std::ranges::for_each(trace, [table = table, run = run, rank = rank, case_name = std::cref(case_name)](const usage_sample& sample) {
                const auto& identity = run.get();
                table.get().row("{},{},{},{},{},{},{},{},{},{},{},{},{}", case_name.get(), identity.backend, name_of(identity.form), identity.ranks,
                    identity.block, rank, field(sample.elapsed_seconds), field(sample.cpu_busy_cores), field(sample.rss_mib),
                    field(sample.device_busy_percent), field(sample.device_memory_mib),
                    field(sample.network_sent_bytes_per_second), field(sample.network_received_bytes_per_second));
            });
        });
        table.close();
    }

    // The seconds of a duration, for a sample.
    [[nodiscard]] inline double seconds_of(std::chrono::steady_clock::duration duration) noexcept
    {
        return std::chrono::duration<double>(duration).count();
    }

    // The times of one sample of a device program from its phase times.
    [[nodiscard]] inline timed_sample sample_of(std::chrono::steady_clock::duration elapsed, const ball::phase_times& phases)
    {
        return {seconds_of(elapsed), phases.seconds(ball::phase::KERNEL).count(), phases.seconds(ball::phase::TRANSFER).count(),
            phases.seconds(ball::phase::NETWORK).count(), std::numeric_limits<double>::quiet_NaN()};
    }
} // namespace descartes_apps

#endif // DESCARTES_APPS_MEASUREMENT_HPP
