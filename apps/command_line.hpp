#ifndef DESCARTES_APPS_COMMAND_LINE_HPP
#define DESCARTES_APPS_COMMAND_LINE_HPP

#include "descartes_orbit_ball/big_integer.hpp"

#include <algorithm>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

// The options of the command-line programs: `--name value` and `--flag`, each named in the
// program's list of known options, so that a misspelt option is an error, not a silent default.
namespace descartes_apps
{
    namespace ball = descartes_orbit_ball;

    // A known option: its name without the dashes and whether it takes a value.
    struct option
    {
        std::string_view name;
        bool takes_value;
        std::string_view help;
    };

    template<typename Value>
    [[nodiscard]] Value parsed(std::string_view text, std::string_view name)
    {
        if constexpr (std::same_as<Value, std::string>)
            return std::string{text};
        else if constexpr (std::same_as<Value, ball::big_integer>)
            return ball::big_integer{text};
        else if constexpr (std::same_as<Value, double>)
        {
            double value = 0;
            const std::from_chars_result result = std::from_chars(text.data(), text.data() + text.size(), value);
            if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
                throw std::invalid_argument{"--" + std::string{name} + " expects a number"};
            return value;
        }
        else
        {
            static_assert(std::integral<Value>, "options are integers, numbers, integers of any size or text");
            Value value{};
            const std::from_chars_result result = std::from_chars(text.data(), text.data() + text.size(), value);
            if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
                throw std::invalid_argument{"--" + std::string{name} + " expects an integer"};
            return value;
        }
    }

    // The values of a comma-separated list, as "0,1".
    template<typename Value>
    [[nodiscard]] std::vector<Value> parsed_list(std::string_view text, std::string_view name)
    {
        return text | std::views::split(',') | std::views::transform([name = name](std::ranges::contiguous_range auto&& piece) {
            return parsed<Value>(std::string_view{std::ranges::data(piece), std::ranges::size(piece)}, name);
        }) | std::ranges::to<std::vector>();
    }

    class command_line
    {
    private:
        std::map<std::string, std::string, std::less<>> values_;

    public:
        // Throws std::invalid_argument for an unknown option, a repeated one, or a value missing.
        command_line(std::span<char* const> arguments, std::span<const option> known)
        {
            std::ranges::for_each(std::views::iota(std::size_t{0}, arguments.size()),
                [this, arguments = arguments, known = known, skip = false](std::size_t index) mutable {
                    if (std::exchange(skip, false))
                        return;
                    const std::string_view argument{arguments[index]};
                    if (!argument.starts_with("--"))
                        throw std::invalid_argument{"unexpected argument " + std::string{argument}};
                    const std::string_view name = argument.substr(2);
                    const std::input_iterator auto found = std::ranges::find(known, name, &option::name);
                    if (found == known.end())
                        throw std::invalid_argument{"unknown option --" + std::string{name}};
                    if (found->takes_value && index + 1 == arguments.size())
                        throw std::invalid_argument{"--" + std::string{name} + " needs a value"};
                    skip = found->takes_value;
                    const std::string_view value = skip ? std::string_view{arguments[index + 1]} : std::string_view{};
                    if (!values_.try_emplace(std::string{name}, value).second)
                        throw std::invalid_argument{"--" + std::string{name} + " is given twice"};
                });
        }

        [[nodiscard]] bool has(std::string_view name) const { return values_.contains(name); }

        // The value of a required option.
        template<typename Value>
        [[nodiscard]] Value get(std::string_view name) const
        {
            auto value = find<Value>(name);
            if (!value)
                throw std::invalid_argument{"--" + std::string{name} + " is required"};
            return *std::move(value);
        }

        template<typename Value>
        [[nodiscard]] Value get_or(std::string_view name, Value fallback) const
        {
            return find<Value>(name).value_or(std::move(fallback));
        }

        template<typename Value>
        [[nodiscard]] std::optional<Value> find(std::string_view name) const
        {
            const auto found = values_.find(name);
            return found == values_.end() ? std::nullopt : std::optional<Value>{parsed<Value>(found->second, name)};
        }

        template<typename Value>
        [[nodiscard]] std::vector<Value> get_list(std::string_view name, std::string_view fallback) const
        {
            const std::input_iterator auto found = values_.find(name);
            return parsed_list<Value>(found == values_.end() ? fallback : std::string_view{found->second}, name);
        }
    };

    // The lines of --help: each option with its value marker and its text.
    [[nodiscard]] inline std::string usage(std::string_view program, std::span<const option> known)
    {
        return std::ranges::fold_left(known, "usage: " + std::string{program} + " [options]\n", [](std::string text, const option& entry) {
            return std::move(text) + "  --" + std::string{entry.name} + (entry.takes_value ? " VALUE" : "") + "\n      "
                + std::string{entry.help} + "\n";
        });
    }
} // namespace descartes_apps

#endif // DESCARTES_APPS_COMMAND_LINE_HPP
