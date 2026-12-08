#ifndef DESCARTES_APPS_INPUT_HPP
#define DESCARTES_APPS_INPUT_HPP

#include "descartes_orbit_ball/input_file.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace descartes_apps
{
    namespace ball = descartes_orbit_ball;

    [[nodiscard]] inline ball::problem_input read_input_file(const std::filesystem::path& path)
    {
        std::ifstream file{path};
        if (!file)
            throw std::runtime_error{"cannot read " + path.string()};
        return ball::read_input(file);
    }

    [[nodiscard]] inline ball::problem_input load_input(const std::filesystem::path& path)
    {
        auto input = read_input_file(path);
        if (ball::form(input.root).sign() != 0)
            throw std::invalid_argument{"the root does not satisfy the Descartes equation"};
        return input;
    }

}

#endif
