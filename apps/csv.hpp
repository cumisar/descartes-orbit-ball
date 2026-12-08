#ifndef DESCARTES_APPS_CSV_HPP
#define DESCARTES_APPS_CSV_HPP

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace descartes_apps
{
    inline std::vector<std::string> csv_fields(std::string_view line)
    {
        std::vector<std::string> fields(1);
        bool quoted = false;
        for (std::size_t i = 0; i < line.size(); ++i)
        {
            const char c = line[i];
            if (c == '"')
            {
                if (quoted && i + 1 < line.size() && line[i + 1] == '"')
                {
                    fields.back() += '"';
                    ++i;
                }
                else
                    quoted = !quoted;
            }
            else if (c == ',' && !quoted)
                fields.emplace_back();
            else if (c != '\r')
                fields.back() += c;
        }
        if (quoted)
            throw std::invalid_argument{"unterminated CSV field"};
        return fields;
    }

    using csv_row = std::map<std::string, std::string>;

    inline std::vector<csv_row> read_csv(const std::filesystem::path& file)
    {
        std::ifstream in{file};
        std::string line;
        if (!in || !std::getline(in, line))
            throw std::runtime_error{"cannot read CSV header: " + file.string()};
        const auto header = csv_fields(line);
        std::vector<csv_row> result;
        while (std::getline(in, line))
        {
            if (line.empty())
                continue;
            const auto fields = csv_fields(line);
            if (fields.size() != header.size())
                throw std::invalid_argument{"wrong CSV field count: " + file.string()};
            csv_row row;
            std::ranges::for_each(std::views::zip(header, fields), [row = std::ref(row)](const auto& field) {
                const auto& [name, value] = field;
                if (!row.get().emplace(name, value).second)
                    throw std::invalid_argument{"duplicate CSV column: " + name};
            });
            result.push_back(std::move(row));
        }
        if (!in.eof() || in.bad())
            throw std::runtime_error{"CSV read failed: " + file.string()};
        return result;
    }

    [[nodiscard]] inline std::string csv_quoted(std::string_view text)
    {
        if (text.find_first_of("\r\n") != std::string_view::npos)
            throw std::invalid_argument{"a CSV field must fit on one line"};
        if (text.find_first_of(",\"") == std::string_view::npos)
            return std::string{text};
        std::string result = "\"";
        result.reserve(text.size() + 2);
        std::ranges::for_each(text, [result = std::ref(result)](char c) {
            if (c == '"')
                result.get() += '"';
            result.get() += c;
        });
        return result + '"';
    }

} // namespace descartes_apps

#endif
