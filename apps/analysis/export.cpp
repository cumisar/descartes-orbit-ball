#include "../../include/descartes_orbit_ball/macos_compat.hpp"
#include "csv.hpp"
#include "command_line.hpp"
#include "analysis/case.hpp"
#include "analysis/output.hpp"
#include "analysis/tables.hpp"
#include "analysis/time_model.hpp"
#include "benchmark/plan.hpp"

#include "descartes_orbit_ball/big_integer.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace descartes_apps::analysis
{
    namespace ball = descartes_orbit_ball;

    namespace
    {
        struct plot_case
        {
            case_layout input;
            std::string work;
            double full_to_coordinate;
        };

        [[nodiscard]] plot_case describe(case_layout input)
        {
            const auto& layout = input.layers;
            const int words = input.words;
            // Every non-root record comes from one accepted candidate. Fixed labels
            // contribute the remaining candidates at the one exceptional layer.
            const std::size_t candidates = layout.entries() - 1 + static_cast<std::size_t>(layout.fixed_labels());
            const auto natural = [](std::size_t count) { return ball::big_integer{std::to_string(count)}; };
            const auto work = natural(layout.layer_start(layout.radius())) * ball::big_integer{3 * words}
                + natural(candidates) * ball::big_integer{4 * words}
                + natural(layout.entries()) * ball::big_integer{4 * words + 3};
            const double ratio = ball::sequential_steps(layout, words, ball::result_kind::RECORDS)
                / ball::sequential_steps(layout, words, ball::result_kind::DELTAS);
            return {std::move(input), work.to_string(), ratio};
        }

        void write_row(std::ostream& out, std::ranges::input_range auto&& fields)
        {
            std::ranges::for_each(descartes_compat::enumerate(fields), [out = std::ref(out)](const auto& numbered) {
                const auto& [index, value] = numbered;
                if (index != 0)
                    out.get().put(',');
                out.get() << csv_quoted(value);
            });
            out.put('\n');
        }

        using trace_identity = std::array<std::string_view, 5>;

        [[nodiscard]] trace_identity trace_of(const csv_row& row)
        {
            return {row.at("case"), row.at("backend"), row.at("output"), row.at("ranks"), row.at("rank")};
        }

        // The views in points borrow the CSV rows for the duration of one export.
        class profile_selection
        {
        private:
            std::size_t first_block_;
            std::map<trace_identity, std::size_t> points_;

            [[nodiscard]] bool in_first_block_(const csv_row& row) const
            {
                return !row.contains("block") || parsed<std::size_t>(row.at("block"), "block") == first_block_;
            }

        public:
            explicit profile_selection(const std::vector<csv_row>& rows)
                : first_block_{std::ranges::fold_left(rows, std::numeric_limits<std::size_t>::max(),
                      [](std::size_t first, const csv_row& row) {
                          return row.contains("block") ? std::min(first, parsed<std::size_t>(row.at("block"), "block")) : first;
                      })}
            {
                std::ranges::for_each(rows, [this](const csv_row& row) {
                    if (in_first_block_(row))
                        ++points_[trace_of(row)];
                });
            }

            [[nodiscard]] bool includes(const csv_row& row) const
            {
                return in_first_block_(row) && points_.at(trace_of(row)) >= 2;
            }
        };

        struct exported_rows
        {
            std::size_t kept = 0;
            std::size_t auxiliary = 0;
            std::set<std::pair<std::string, std::string>> standalone_cuda; // (case, output)
        };

        void check_sample(const csv_row& row, const plot_case& facts)
        {
            const auto& input = facts.input;
            if (parsed<std::size_t>(row.at("radius"), "radius") != input.radius
                || parsed<std::size_t>(row.at("entries"), "entries") != input.layers.entries()
                || parsed<int>(row.at("words"), "words") != input.words)
                throw std::invalid_argument{"raw measurements differ from the input plan"};
        }

        void write_cuda_memory(const std::filesystem::path& output, const exported_rows& samples,
            const std::map<std::string, plot_case>& cases)
        {
            if (samples.standalone_cuda.empty())
                return;
            auto out = created(output);
            descartes_compat::println(out, "case,backend,output,ranks,root,radius,words,device_live_bytes,device_reserved_bytes,host_result_bytes");
            std::ranges::for_each(samples.standalone_cuda, [out = std::ref(out), cases = std::cref(cases)](const auto& variant) {
                const auto& [name, form] = variant;
                const auto& input = cases.get().at(name).input;
                const auto kind = form == "full" ? ball::result_kind::RECORDS : ball::result_kind::DELTAS;
                const auto memory = memory_bytes_of(input.layers, input.words, kind);
                descartes_compat::println(out.get(), "{},cuda,{},1,{},{},{},{},{},{}", csv_quoted(name), form, csv_quoted(input.root),
                    input.radius, input.words, memory.device_live, memory.device_reserved, memory.host_result);
            });
            out.close();
        }

        void write_projected_row(std::ostream& out, const std::vector<std::string>& columns, const csv_row& row,
            const plot_case& facts, std::string_view table)
        {
            // Raw bounds use the matching sequential representation (A4/A7).
            std::string scaled_cap;
            if (table == "analytical.csv" && row.at("output") == "coordinate" && !row.at("speedup_cap").empty())
                scaled_cap = std::format("{:.17g}", std::stod(row.at("speedup_cap")) * facts.full_to_coordinate);
            write_row(out, columns | std::views::transform(
                [row = std::cref(row), table = table, work = std::string_view{facts.work}, cap = std::string_view{scaled_cap}](
                    const std::string& column) -> std::string_view {
                    if (table == "samples.csv" && column == "work")
                        return work;
                    if (column == "speedup_cap" && !cap.empty())
                        return cap;
                    return row.get().at(column);
                }));
        }

        [[nodiscard]] exported_rows export_table(const std::filesystem::path& input, const std::filesystem::path& output,
            const std::map<std::string, plot_case>& cases)
        {
            if (!std::filesystem::exists(input))
                return {};
            std::ifstream original{input};
            std::string header;
            std::getline(original, header);
            auto columns = csv_fields(header);
            const auto rows = read_csv(input);
            const std::string table = input.filename().string();
            const bool samples = table == "samples.csv";
            std::optional<profile_selection> profile;
            if (table == "usage.csv")
                profile.emplace(rows);
            if (samples && !std::ranges::contains(columns, std::string_view{"work"}))
                columns.push_back("work");

            std::ofstream out{output};
            write_row(out, columns);
            exported_rows counts;
            std::size_t written = 0;
            std::ranges::for_each(rows, [out = std::ref(out), columns = std::cref(columns), cases = std::cref(cases),
                                        profile = std::cref(profile), counts = std::ref(counts), written = std::ref(written),
                                        samples = samples, table = std::string_view{table}](const csv_row& row) {
                const auto& backend = row.at("backend");
                const auto& output = row.at("output");
                if (backend != "sequential" && backend != "cuda" && backend != "cuda_mpi")
                    throw std::invalid_argument{"no plotting variant for " + backend};
                if (output != "full" && output != "coordinate")
                    throw std::invalid_argument{"unknown output representation"};
                if (backend == "sequential" && output == "coordinate")
                {
                    counts.get().auxiliary += samples;
                    return;
                }
                if (profile.get() && !profile.get()->includes(row))
                    return;
                const auto& facts = cases.get().at(row.at("case"));
                if (samples)
                {
                    check_sample(row, facts);
                    if (backend == "cuda")
                    {
                        if (parsed<std::size_t>(row.at("ranks"), "ranks") != 1)
                            throw std::invalid_argument{"standalone CUDA uses one rank"};
                        counts.get().standalone_cuda.emplace(row.at("case"), output);
                    }
                }
                write_projected_row(out.get(), columns.get(), row, facts, table);
                counts.get().kept += samples;
                ++written.get();
            });
            out.close();
            if (!out)
                throw std::runtime_error{"cannot write plot input " + table};
            if (written == 0)
                std::filesystem::remove(output);
            return counts;
        }
    }

    void write_plot_input(const std::filesystem::path& plan_file, const std::filesystem::path& results,
        const std::filesystem::path& output)
    {
        const auto source = std::filesystem::absolute(results).lexically_normal();
        const auto target = std::filesystem::absolute(output).lexically_normal();
        if (source == target || (std::filesystem::exists(target) && !std::filesystem::is_empty(target)))
            throw std::invalid_argument{"plot input needs a fresh directory separate from raw measurements"};
        if (!std::filesystem::is_regular_file(source / "samples.csv"))
            throw std::invalid_argument{"plot export requires a sample table"};

        const auto plan_path = std::filesystem::absolute(plan_file);
        const benchmark_plan plan = load_plan(plan_path);
        std::map<std::string, plot_case> cases;
        std::ranges::for_each(plan.inputs, [cases = std::ref(cases)](const benchmark_input& input) {
            cases.get().emplace(input.name, describe(read_case(input.file)));
        });

        std::filesystem::create_directories(target);
        {
            std::ofstream pending{target / "manifest.json"};
            pending << "{\"status\":\"running\"}\n";
        }
        const auto counts = export_table(source / "samples.csv", target / "samples.csv", cases);
        write_cuda_memory(target / "cuda-memory.csv", counts, cases);
        const std::array names{"process-times.csv", "usage.csv", "analytical.csv"};
        std::ranges::for_each(names, [source = std::cref(source), target = std::cref(target), cases = std::cref(cases)](const char* name) {
            (void)export_table(source.get() / name, target.get() / name, cases.get());
        });
        if (std::filesystem::exists(source / "manifest.json"))
            std::filesystem::copy_file(source / "manifest.json", target / "manifest.json", std::filesystem::copy_options::overwrite_existing);
        else
        {
            std::ofstream complete{target / "manifest.json"};
            complete << "{\"status\":\"complete\"}\n";
        }
        std::ofstream note{target / "export-info.txt"};
        descartes_compat::println(note, "raw={}\nplan={}\nwork=word steps of the sequential full-record baseline\nreference=sequential/full\nusage=first block only; at least two samples; one invocation per configuration\nsamples={}\nauxiliary_cpu_coordinate_samples={}\nRaw measurements and times are unchanged. Auxiliary samples remain in raw files.",
            source.string(), plan_path.string(), counts.kept, counts.auxiliary);
        std::println("plot-input={} samples={} auxiliary={}", target.string(), counts.kept, counts.auxiliary);
    }
}
