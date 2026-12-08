#ifndef DESCARTES_APPS_CALIBRATION_HPP
#define DESCARTES_APPS_CALIBRATION_HPP

// CSV input is deliberately small and
// shared by calibration and prediction. No measured builder time is used to fit a rate.
#include "command_line.hpp"
#include "csv.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace descartes_apps
{
    inline double positive_number(const std::string& text)
    {
        std::size_t used = 0;
        const double value = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(value) || value <= 0)
            throw std::invalid_argument{"expected a finite positive rate: " + text};
        return value;
    }

    inline double median(std::vector<double> values)
    {
        if (values.empty())
            throw std::invalid_argument{"no calibration samples"};
        const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
        std::ranges::nth_element(values, middle);
        return values.size() % 2 ? *middle : std::midpoint(*std::ranges::max_element(values.begin(), middle), *middle);
    }

    using calibration_key = std::pair<std::size_t, std::string>;
    using calibration_rates = std::map<calibration_key, double>;

    inline calibration_rates read_calibration(const std::filesystem::path& file)
    {
        calibration_rates result;
        std::ranges::for_each(read_csv(file), [result = std::ref(result)](const csv_row& row) {
            const calibration_key key{parsed<std::size_t>(row.at("ranks"), "ranks"), row.at("metric")};
            if (!result.get().emplace(key, positive_number(row.at("value"))).second)
                throw std::invalid_argument{"duplicate calibration rate: " + key.second};
        });
        return result;
    }
} // namespace descartes_apps

#endif
