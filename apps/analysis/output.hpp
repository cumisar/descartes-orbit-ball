#ifndef DESCARTES_APPS_ANALYSIS_OUTPUT_HPP
#define DESCARTES_APPS_ANALYSIS_OUTPUT_HPP

#include "descartes_orbit_ball/exact_quadruple.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>

namespace descartes_apps::analysis
{
    namespace ball = descartes_orbit_ball;

    [[nodiscard]] inline std::ofstream created(const std::filesystem::path& path)
    {
        std::ofstream out{path};
        if (!out)
            throw std::runtime_error{"cannot write " + path.string()};
        out.exceptions(std::ios::badbit | std::ios::failbit);
        return out;
    }

    [[nodiscard]] inline std::string root_text(const ball::exact_quadruple& b)
    {
        return std::format("({}, {}, {}, {})", b[0].to_string(), b[1].to_string(), b[2].to_string(), b[3].to_string());
    }

}

#endif
