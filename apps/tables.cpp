#include "analysis/tables.hpp"
#include "command_line.hpp"

#include "descartes_orbit_ball/layout.hpp"

#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <print>
#include <span>
#include <stdexcept>
#include <string>

namespace
{
    using descartes_apps::command_line;
    using descartes_apps::option;

    constexpr std::array<option, 12> OPTIONS{{
        {"output", true, "the directory of the tables"},
        {"radius", true, "the radius of article-structure.csv (default 12)"},
        {"scale-exponent", true, "k: article-structure.csv also for 10^k b0 (default 32)"},
        {"graph-radius", true, "the radius of information-graph.json, whose root is (15, 38, 2, 3) (default 3)"},
        {"memory-radius", true, "memory.csv for the radii 1..this one, for the root (-3, 5, 8, 8) (default 20)"},
        {"device-limit-bytes", true, "the memory of the GPU in memory.csv (default 11560000000, a K40s)"},
        {"analytical", false, "write analytical.csv instead of the exact tables"},
        {"plot-input", false, "export a separate view in the established plotter's format; raw data stay unchanged"},
        {"calibration", true, "independent rates from descartes_calibrate"},
        {"plan", true, "the benchmark plan identifying the concrete input files"},
        {"results", true, "collection directory containing samples.csv"},
        {"help", false, "print this text"},
    }};

    int tables(const command_line& options)
    {
        const auto radius = options.get_or<std::size_t>("radius", 12);
        const auto graph_radius = options.get_or<std::size_t>("graph-radius", 3);
        const auto memory_radius = options.get_or<std::size_t>("memory-radius", 20);
        using descartes_orbit_ball::MAX_RADIUS;
        if (radius > MAX_RADIUS || graph_radius > MAX_RADIUS || memory_radius > MAX_RADIUS)
            throw std::length_error{"table radius exceeds MAX_RADIUS"};
        const std::filesystem::path directory = options.get<std::string>("output");
        std::filesystem::create_directories(directory);
        descartes_apps::analysis::write_structure(directory, radius, options.get_or<unsigned>("scale-exponent", 32));
        descartes_apps::analysis::write_graph(directory, graph_radius);
        descartes_apps::analysis::write_memory(directory, memory_radius, options.get_or<unsigned long long>("device-limit-bytes", 11'560'000'000ULL));
        std::println("tables={}", directory.string());
        return 0;
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        const command_line options{std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, OPTIONS};
        if (options.has("help"))
        {
            std::print("{}", descartes_apps::usage("descartes_tables", OPTIONS));
            return 0;
        }
        if (options.has("analytical") && options.has("plot-input"))
            throw std::invalid_argument{"choose --analytical or --plot-input"};
        if (options.has("plot-input"))
        {
            descartes_apps::analysis::write_plot_input(options.get<std::string>("plan"),
                options.get<std::string>("results"), options.get<std::string>("output"));
            return 0;
        }
        if (options.has("analytical"))
        {
            descartes_apps::analysis::write_predictions(options.get<std::string>("plan"), options.get<std::string>("calibration"),
                options.get<std::string>("results"), options.get<std::string>("output"));
            return 0;
        }
        return tables(options);
    }
    catch (const std::exception& error)
    {
        std::println(stderr, "descartes_tables: {}", error.what());
        return 2;
    }
}
