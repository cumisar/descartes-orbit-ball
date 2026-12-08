#ifndef DESCARTES_ORBIT_BALL_INPUT_FILE_HPP
#define DESCARTES_ORBIT_BALL_INPUT_FILE_HPP

#include "macos_compat.hpp"
#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <functional>
#include <istream>
#include <iterator>
#include <optional>
#include <ostream>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// The input (b0, d) of section M1 as a text file, with how the generator made it, so that
// generation stays outside the timed programs and check_input can check the file later.
//
//   descartes-input 1
//   root -13 14 39 42
//   radius 12
//   words 1
//   generator packing-bound 1000 fixed-labels 0 1 steps 3 scale 1 seed 7
//   chosen-root -3 5 8 8
//   chosen-fixed-labels 0
//
// The last three lines are present for generated inputs only.
namespace descartes_orbit_ball
{
    // The parameters of generate(K, Omega, t, k) (theorem 4 of test_generation) and its choices.
    struct [[nodiscard]] generation_record
    {
        long long packing_bound;
        std::vector<int> fixed_label_counts;
        long long steps;
        big_integer scale;
        unsigned long long seed;
        exact_quadruple chosen_root;
        int chosen_fixed_labels;

        [[nodiscard]] bool operator==(const generation_record& other) const = default;
    };

    struct [[nodiscard]] problem_input
    {
        exact_quadruple root;
        std::size_t radius;
        std::optional<generation_record> generation;

        // W(b0, d) (lemma M7).
        [[nodiscard]] int words() const { return required_words(root, radius); }

        [[nodiscard]] bool operator==(const problem_input& other) const = default;
    };

    namespace detail
    {
        inline constexpr std::string_view INPUT_HEADER = "descartes-input 1";

        // The words of a line after its key, which must be `key`.
        [[nodiscard]] inline std::vector<std::string> line_words(std::istream& in, std::string_view key)
        {
            std::string line;
            if (!std::getline(in, line))
                throw std::invalid_argument{"the input file ends before its " + std::string{key} + " line"};
            std::vector<std::string> words = line | std::views::split(' ')
                | std::views::filter([](std::ranges::forward_range auto&& word) { return !std::ranges::empty(word); })
                | std::views::transform([](std::ranges::contiguous_range auto&& word) {
                      return std::string{std::ranges::data(word), std::ranges::size(word)};
                  })
                | std::ranges::to<std::vector>();
            if (words.empty() || words.front() != key)
                throw std::invalid_argument{"expected the " + std::string{key} + " line, read: " + line};
            words.erase(words.begin());
            return words;
        }

        [[nodiscard]] inline exact_quadruple quadruple_of(const std::vector<std::string>& words)
        {
            if (words.size() != 4)
                throw std::invalid_argument{"a quadruple needs four integers"};
            return {big_integer{words[0]}, big_integer{words[1]}, big_integer{words[2]}, big_integer{words[3]}};
        }

        // An integer of type Value, the whole text; throws std::invalid_argument otherwise.
        template<std::integral Value>
        [[nodiscard]] Value integer_of(std::string_view text)
        {
            Value value{};
            const std::from_chars_result result = std::from_chars(text.data(), text.data() + text.size(), value);
            if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
                throw std::invalid_argument{"expected an integer in range, read " + std::string{text}};
            return value;
        }

        [[nodiscard]] inline std::string_view take_field(std::span<const std::string>& fields, std::string_view name)
        {
            if (fields.size() < 2 || fields.front() != name)
                throw std::invalid_argument{"expected generator field " + std::string{name}};
            const std::string_view value = fields[1];
            fields = fields.subspan(2);
            return value;
        }

        [[nodiscard]] inline generation_record read_generation(std::istream& in)
        {
            const std::vector<std::string> tokens = line_words(in, "generator");
            std::span<const std::string> fields{tokens};
            const long long bound = integer_of<long long>(take_field(fields, "packing-bound"));
            if (fields.empty() || fields.front() != "fixed-labels")
                throw std::invalid_argument{"expected generator field fixed-labels"};
            fields = fields.subspan(1);
            const auto steps_field = std::ranges::find(fields, std::string_view{"steps"});
            auto fixed_counts = std::ranges::subrange{fields.begin(), steps_field}
                | std::views::transform([](const std::string& word) { return integer_of<int>(word); })
                | std::ranges::to<std::vector>();
            fields = std::span<const std::string>{steps_field, fields.end()};
            const long long steps = integer_of<long long>(take_field(fields, "steps"));
            big_integer scale{take_field(fields, "scale")};
            const auto seed = integer_of<unsigned long long>(take_field(fields, "seed"));
            if (!fields.empty())
                throw std::invalid_argument{"unexpected fields after the generator seed"};
            exact_quadruple chosen_root = quadruple_of(line_words(in, "chosen-root"));
            const std::vector<std::string> chosen_fixed = line_words(in, "chosen-fixed-labels");
            if (chosen_fixed.size() != 1)
                throw std::invalid_argument{"the chosen-fixed-labels line holds one number"};
            return {bound, std::move(fixed_counts), steps, std::move(scale), seed, std::move(chosen_root), integer_of<int>(chosen_fixed.front())};
        }

        inline void print_quadruple(std::ostream& out, std::string_view key, const exact_quadruple& b)
        {
            descartes_compat::println(out, "{} {} {} {} {}", key, b[0].to_string(), b[1].to_string(), b[2].to_string(), b[3].to_string());
        }
    } // namespace detail

    // Reads the file format above; throws std::invalid_argument for a malformed file and when
    // its words line disagrees with W(b0, d).
    [[nodiscard]] inline problem_input read_input(std::istream& in)
    {
        std::string header;
        if (!std::getline(in, header) || header != detail::INPUT_HEADER)
            throw std::invalid_argument{"not a Descartes input file"};
        problem_input input{detail::quadruple_of(detail::line_words(in, "root")), 0, std::nullopt};
        const std::vector<std::string> radius = detail::line_words(in, "radius");
        const std::vector<std::string> words = detail::line_words(in, "words");
        if (radius.size() != 1 || words.size() != 1)
            throw std::invalid_argument{"the radius and words lines hold one number each"};
        input.radius = detail::integer_of<std::size_t>(radius.front());
        if (input.radius > MAX_RADIUS && !is_zero(input.root))
            throw std::invalid_argument{"the input radius exceeds the supported ball size"};
        if (detail::integer_of<int>(words.front()) != input.words())
            throw std::invalid_argument{"the words line disagrees with W(b0, d)"};
        if (in >> std::ws; !in.eof())
        {
            input.generation = detail::read_generation(in);
            in >> std::ws;
        }
        if (in.bad() || !in.eof())
            throw std::invalid_argument{"unexpected data or read error at the end of the input file"};
        return input;
    }

    inline void write_input(std::ostream& out, const problem_input& input)
    {
        descartes_compat::println(out, "{}", detail::INPUT_HEADER);
        detail::print_quadruple(out, "root", input.root);
        descartes_compat::println(out, "radius {}", input.radius);
        descartes_compat::println(out, "words {}", input.words());
        if (!input.generation)
            return;
        const generation_record& made = *input.generation;
        const std::string counts = std::ranges::fold_left(made.fixed_label_counts, std::string{}, [](std::string text, int count) {
            return std::move(text) + " " + std::to_string(count);
        });
        descartes_compat::println(out, "generator packing-bound {} fixed-labels{} steps {} scale {} seed {}", made.packing_bound, counts,
            made.steps, made.scale.to_string(), made.seed);
        detail::print_quadruple(out, "chosen-root", made.chosen_root);
        descartes_compat::println(out, "chosen-fixed-labels {}", made.chosen_fixed_labels);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_INPUT_FILE_HPP
