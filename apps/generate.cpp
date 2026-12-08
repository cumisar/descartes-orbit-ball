// descartes_generate: an input file (b0, d) for the builders (sections 2-3 of test_generation).
#include "command_line.hpp"

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/generation.hpp"
#include "descartes_orbit_ball/input_file.hpp"
#include "descartes_orbit_ball/properties.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/width.hpp"

#if defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_apps::command_line;
    using descartes_apps::option;

    constexpr std::array<option, 14> OPTIONS{{
        {"from", true, "reuse b0 and its provenance from an existing input; change radius or coordinate width"},
        {"packing-bound", true, "K: the packing's root quadruple has v_0 in -K..-1 (default 1000)"},
        {"fixed-labels", true, "Omega: the allowed numbers of fixed labels of the root, as 0,1 (default 0,1)"},
        {"control", true, "a control root by its number of fixed labels, 2, 1 or 0, instead of a random packing"},
        {"steps", true, "t: the steps of the walk away from the root, so l_* = t when the root has a fixed label (default 0)"},
        {"scale", true, "k: the factor of the input, of any size and sign (default 1)"},
        {"words", true, "W*: multiply the input by 2^s for coordinates of exactly W* words at radius d (lemma 9(b))"},
        {"radius", true, "d"},
        {"entries", true, "phi_*: the least d with at least this many records (lemma 10), instead of --radius"},
        {"memory-mib", true, "largest complete ball whose full output fits this many MiB; auto uses half of installed RAM; instead of --radius/--entries"},
        {"max-radius", true, "upper radius for --memory-mib selection"},
        {"seed", true, "the seed of the random choices (default 1)"},
        {"output", true, "the input file to write (default: standard output)"},
        {"help", false, "print this text"},
    }};

    [[nodiscard]] std::size_t physical_ram_bytes()
    {
#if defined(__APPLE__)
        std::size_t bytes = 0;
        std::size_t size = sizeof(bytes);
        if (::sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 && size == sizeof(bytes) && bytes != 0)
            return bytes;
#elif defined(__linux__)
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_size > 0
            && static_cast<std::size_t>(pages) <= std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(page_size))
            return static_cast<std::size_t>(pages) * static_cast<std::size_t>(page_size);
#endif
        throw std::runtime_error{"cannot detect installed RAM; give --memory-mib a positive MiB budget"};
    }

    [[nodiscard]] std::size_t memory_budget(std::string_view value)
    {
        if (value == "auto")
            return physical_ram_bytes() / 2;
        constexpr std::size_t MIB = 1024 * 1024;
        const std::size_t mib = descartes_apps::parsed<std::size_t>(value, "memory-mib");
        if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / MIB)
            throw std::invalid_argument{"--memory-mib must be a positive budget representable in bytes"};
        return mib * MIB;
    }

    struct OutputStorage
    {
        std::size_t entries;
        std::size_t bytes_per_record;
    };

    [[nodiscard]] OutputStorage storage_of(const ball::exact_quadruple& b0, std::size_t radius, int words)
    {
        return ball::with_width(words, [b0 = std::cref(b0), radius = radius]<int W>() -> OutputStorage {
            return {ball::entries_of(*ball::encoded<W>(b0.get()), radius), sizeof(ball::record<W>)};
        });
    }

    [[nodiscard]] std::size_t memory_radius(const ball::exact_quadruple& b0, std::size_t budget, std::optional<int> target_words,
        std::size_t max_radius)
    {
        const auto fits = [b0 = std::cref(b0), budget = budget, target_words = target_words](std::size_t radius) {
            const int required = ball::required_words(b0.get(), radius);
            const int words = target_words.value_or(required);
            if (words < required || words > ball::MAX_WORDS)
                return false;
            const OutputStorage storage = storage_of(b0.get(), radius, words);
            return storage.entries <= budget / storage.bytes_per_record;
        };
        const auto radii = std::views::iota(std::size_t{0}, std::min(max_radius, ball::MAX_RADIUS) + 1);
        const auto end = std::ranges::partition_point(radii, fits);
        if (end == radii.begin())
            throw std::invalid_argument{"the root record does not fit the memory/width budget"};
        return *std::ranges::prev(end);
    }

    // b0 = k walk(v^pi, t) for a uniformly chosen packing (theorem 4), with its provenance.
    ball::problem_input generated(const command_line& options, std::mt19937_64& engine)
    {
        const long long bound = options.get_or<long long>("packing-bound", 1000);
        const std::vector<int> counts = options.get_list<int>("fixed-labels", "0,1");
        const long long steps = options.get_or<long long>("steps", 0);
        const ball::big_integer scale = options.get_or<ball::big_integer>("scale", 1);
        if (steps < 0)
            throw std::invalid_argument{"--steps must not be negative"};
        const ball::generated_input made = ball::generate(bound, counts, static_cast<std::size_t>(steps), scale, engine);
        return {made.b0, 0, ball::generation_record{bound, counts, steps, scale, options.get_or<unsigned long long>("seed", 1), made.root,
            made.fixed_labels}};
    }

    // k walk(v^pi, t) for a control root of lemma 11; check_input does not apply to it.
    ball::problem_input control(const command_line& options, std::mt19937_64& engine)
    {
        if (options.has("packing-bound") || options.has("fixed-labels"))
            throw std::invalid_argument{"--control chooses the root: drop --packing-bound and --fixed-labels"};
        const int fixed = options.get<int>("control");
        const long long steps = options.get_or<long long>("steps", 0);
        const ball::big_integer scale = options.get_or<ball::big_integer>("scale", 1);
        if (steps < 0 || scale.sign() == 0)
            throw std::invalid_argument{"--steps must not be negative and --scale must not be zero"};
        const ball::exact_quadruple root = ball::control_root(fixed);
        const ball::permutation arrangement = ball::random_permutation(engine);
        return {ball::control_input(root, arrangement, static_cast<std::size_t>(steps), scale, engine), 0, std::nullopt};
    }

    [[nodiscard]] ball::problem_input from_input(const command_line& options)
    {
        constexpr std::array<std::string_view, 6> GENERATION_OPTIONS{"packing-bound", "fixed-labels", "control", "steps", "scale", "seed"};
        if (std::ranges::any_of(GENERATION_OPTIONS, [options = std::cref(options)](std::string_view name) { return options.get().has(name); }))
            throw std::invalid_argument{"--from cannot be combined with root-generation options"};
        std::ifstream file{options.get<std::string>("from")};
        if (!file)
            throw std::runtime_error{"cannot read --from input"};
        auto input = ball::read_input(file);
        if (ball::form(input.root).sign() != 0)
            throw std::invalid_argument{"the root does not satisfy the Descartes equation"};
        return input;
    }

    int generate(const command_line& options)
    {
        if (options.has("radius") + options.has("entries") + options.has("memory-mib") != 1)
            throw std::invalid_argument{"give exactly one of --radius, --entries and --memory-mib"};
        if (options.has("max-radius") && !options.has("memory-mib"))
            throw std::invalid_argument{"--max-radius requires --memory-mib"};
        const auto target_words = options.find<int>("words");
        if (target_words && (*target_words < 1 || *target_words > ball::MAX_WORDS))
            throw std::invalid_argument{"--words must be in 1..MAX_WORDS"};
        const auto target_radius = options.find<std::size_t>("radius");
        std::mt19937_64 engine{options.get_or<std::mt19937_64::result_type>("seed", 1)};
        ball::problem_input input = options.has("from") ? from_input(options)
                                                       : options.has("control") ? control(options, engine) : generated(options, engine);
        if (target_radius && *target_radius > ball::MAX_RADIUS && !ball::is_zero(input.root))
            throw std::invalid_argument{"--radius exceeds the supported ball size"};
        // Scaling keeps the layer sizes (lemma 3(b) of test_generation), so the radius comes first.
        std::optional<std::size_t> budget;
        if (const auto memory = options.find<std::string>("memory-mib"))
        {
            budget = memory_budget(*memory);
            input.radius = memory_radius(input.root, *budget, target_words,
                options.get_or<std::size_t>("max-radius", ball::MAX_RADIUS));
        }
        else
            input.radius = target_radius ? *target_radius : ball::radius_for_entries(input.root, options.get<std::size_t>("entries"));
        if (target_words)
        {
            if (ball::is_zero(input.root))
            {
                if (*target_words != 1)
                    throw std::invalid_argument{"the zero orbit has coordinate width 1"};
            }
            else
            {
                const auto factor = ball::big_integer{1} << ball::scale_exponent(input.root, input.radius, *target_words);
                input.root = ball::scaled(input.root, factor);
                if (input.generation)
                    input.generation->scale *= factor;
            }
        }
        const int words = input.words();
        if (words > ball::MAX_WORDS)
            throw std::invalid_argument{"the input needs W = " + std::to_string(words) + " words, more than MAX_WORDS"};
        if (budget)
        {
            const OutputStorage storage = storage_of(input.root, input.radius, words);
            std::println(stderr, "memory_budget_bytes={} radius={} words={} entries={} full_output_bytes={}",
                *budget, input.radius, words, storage.entries, storage.entries * storage.bytes_per_record);
        }
        if (const std::optional<std::string> path = options.find<std::string>("output"))
        {
            std::ofstream file{*path};
            if (!file)
                throw std::runtime_error{"cannot write " + *path};
            ball::write_input(file, input);
            file.close();
            if (!file)
                throw std::runtime_error{"cannot finish writing " + *path};
        }
        else
        {
            ball::write_input(std::cout, input);
            if (!std::cout.flush())
                throw std::runtime_error{"cannot finish writing the input to standard output"};
        }
        return 0;
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        const command_line options{std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, OPTIONS};
        if (options.has("help"))
        {
            std::print("{}", descartes_apps::usage("descartes_generate", OPTIONS));
            return 0;
        }
        return generate(options);
    }
    catch (const std::exception& error)
    {
        std::println(stderr, "descartes_generate: {}", error.what());
        return 2;
    }
}
