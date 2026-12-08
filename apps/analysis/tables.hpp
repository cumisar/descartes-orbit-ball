#ifndef DESCARTES_APPS_ANALYSIS_TABLES_HPP
#define DESCARTES_APPS_ANALYSIS_TABLES_HPP

#include <cstddef>
#include <filesystem>

namespace descartes_apps::analysis
{
    void write_structure(const std::filesystem::path& directory, std::size_t radius, unsigned scale_exponent);
    void write_graph(const std::filesystem::path& directory, std::size_t radius);
    void write_memory(const std::filesystem::path& directory, std::size_t radius, unsigned long long device_limit);

    void write_predictions(const std::filesystem::path& plan, const std::filesystem::path& calibration,
        const std::filesystem::path& results, const std::filesystem::path& output);
    void write_plot_input(const std::filesystem::path& plan, const std::filesystem::path& results,
        const std::filesystem::path& output);
}

#endif
