#ifndef DESCARTES_APPS_ANALYSIS_CASE_HPP
#define DESCARTES_APPS_ANALYSIS_CASE_HPP

#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/structure.hpp"

#include <cstddef>
#include <filesystem>
#include <string>

namespace descartes_apps::analysis
{
    struct case_layout
    {
        std::size_t radius;
        int words;
        bool zero;
        descartes_orbit_ball::ball_layout layers;
        std::string root;
    };

    [[nodiscard]] case_layout read_case(const std::filesystem::path& path);
    [[nodiscard]] descartes_orbit_ball::memory_counts<std::string> memory_bytes_of(
        const descartes_orbit_ball::ball_layout& layout, int words, descartes_orbit_ball::result_kind kind);
}

#endif
