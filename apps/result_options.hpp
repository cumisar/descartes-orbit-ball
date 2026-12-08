#ifndef DESCARTES_APPS_RESULT_OPTIONS_HPP
#define DESCARTES_APPS_RESULT_OPTIONS_HPP

#include "command_line.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/verification.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace descartes_apps
{
    // The options every builder takes.
    inline constexpr option INPUT_OPTION{"input", true, "the input file written by descartes_generate"};
    inline constexpr option RESULT_OPTION{"result", true, "full: the records N_i (default); coordinate: the deltas of section A3"};
    inline constexpr option RECORDS_OPTION{"records", true, "write the last build's result to this file, for descartes_verify"};
    inline constexpr option SKIP_OPTION{"skip-verification", false, "do not check each build in memory after it"};
    inline constexpr option HELP_OPTION{"help", false, "print this text"};

    // The records N_i (section M2) or the one-coordinate representation (section A3).
    enum class result_form
    {
        FULL,
        COORDINATE,
    };

    [[nodiscard]] inline result_form result_form_of(const command_line& options)
    {
        const std::string form = options.get_or<std::string>("result", "full");
        if (form == "full")
            return result_form::FULL;
        if (form == "coordinate")
            return result_form::COORDINATE;
        throw std::invalid_argument{"--result is full or coordinate"};
    }

    [[nodiscard]] constexpr std::string_view name_of(result_form form) noexcept
    {
        return form == result_form::FULL ? "full" : "coordinate";
    }

    [[nodiscard]] constexpr ball::result_kind kind_of(result_form form) noexcept
    {
        return form == result_form::FULL ? ball::result_kind::RECORDS : ball::result_kind::DELTAS;
    }

    [[nodiscard]] constexpr std::string_view name_of(ball::verdict answer) noexcept
    {
        return answer == ball::verdict::ACCEPTED ? "accepted" : "rejected";
    }

    // The header of a whole result, or of process r's part of a distributed one.
    [[nodiscard]] constexpr ball::result_header header_of(int words, result_form form, std::size_t radius, std::size_t processes = 1,
        std::size_t balance = 1, std::size_t rank = 0) noexcept
    {
        return {{}, ball::RESULT_VERSION, static_cast<ball::word>(words), kind_of(form), radius, processes, balance, rank, 0};
    }
} // namespace descartes_apps

#endif
