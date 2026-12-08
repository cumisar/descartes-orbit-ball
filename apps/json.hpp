#ifndef DESCARTES_APPS_JSON_HPP
#define DESCARTES_APPS_JSON_HPP

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace descartes_apps
{
    // A JSON string's contents: quotes and backslashes escaped, control characters as \u.
    [[nodiscard]] inline std::string json_escaped(std::string_view text)
    {
        return std::ranges::fold_left(text, std::string{}, [](std::string escaped, char character) {
            if (character == '"' || character == '\\')
                return std::move(escaped) + '\\' + character;
            if (static_cast<unsigned char>(character) < 0x20)
                return std::move(escaped) + std::format("\\u{:04x}", static_cast<unsigned>(character));
            return std::move(escaped) + character;
        });
    }

}

#endif
