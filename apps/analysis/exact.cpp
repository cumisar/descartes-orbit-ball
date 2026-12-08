#include "../../include/descartes_orbit_ball/macos_compat.hpp"
#include "analysis/case.hpp"
#include "analysis/tables.hpp"
#include "analysis/output.hpp"

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/properties.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/structure.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace descartes_apps::analysis
{
    namespace ball = descartes_orbit_ball;

    // The control roots of lemma 11 of test_generation by their numbers of fixed labels.
    constexpr std::array<int, 3> FIXED_LABELS{0, 1, 2};
    constexpr int MEMORY_FIXED_LABELS = 0;
    constexpr std::array<ball::result_kind, 2> KINDS{ball::result_kind::RECORDS, ball::result_kind::DELTAS};

    [[nodiscard]] constexpr std::string_view name_of(ball::result_kind kind) noexcept
    {
        return kind == ball::result_kind::RECORDS ? "full" : "coordinate";
    }

    // The layers of b0 at radius d, built in its width.
    [[nodiscard]] std::vector<ball::layer_structure> structure_of(const ball::exact_quadruple& b0, std::size_t radius)
    {
        return ball::with_width(ball::required_words(b0, radius), [b0 = std::cref(b0), radius = radius]<int W>() {
            std::vector<ball::record<W>> storage(ball::entries_of(*ball::encoded<W>(b0.get()), radius));
            std::vector<ball::layer_structure> layers;
            layers.reserve(radius + 1);
            ball::layer_structure_of<W>(b0.get(), radius, storage, std::back_inserter(layers));
            return layers;
        });
    }

    // W2 and W3: every control root and its scale 10^k, layer by layer.
    void write_structure(const std::filesystem::path& directory, std::size_t radius, unsigned scale_exponent)
    {
        std::ofstream out = created(directory / "article-structure.csv");
        descartes_compat::println(out, "family,scale_exponent,root,layer,accepted,tier_width,word_bound,max_bits,bits_bound");
        const ball::big_integer scale = ball::power(ball::big_integer{10}, scale_exponent);
        std::ranges::for_each(descartes_compat::cartesian_product(FIXED_LABELS, std::array{0U, scale_exponent}),
            [out = std::ref(out), radius = radius, scale = std::cref(scale)](std::tuple<int, unsigned> chosen) {
                const auto [fixed, exponent] = chosen;
                const ball::exact_quadruple root = ball::control_root(fixed);
                const ball::exact_quadruple b0 = exponent == 0 ? root : ball::scaled(root, scale.get());
                std::ranges::for_each(structure_of(b0, radius),
                    [out = out, fixed = fixed, exponent = exponent, text = root_text(root)](const ball::layer_structure& layer) {
                        descartes_compat::println(out.get(), "omega-{},{},\"{}\",{},{},{},{},{},{}", fixed, exponent, text, layer.layer, layer.entries,
                            layer.tier_width, layer.word_bound, layer.max_bits, layer.bits_bound);
                    });
            });
        out.close();
    }

    // R8: the device and host memory of the program for a GPU on (-3, 5, 8, 8), the root of the
    // greatest growth (omega = 0), at the radii 1..D.
    void write_memory(const std::filesystem::path& directory, std::size_t radius, unsigned long long limit)
    {
        const ball::exact_quadruple root = ball::control_root(MEMORY_FIXED_LABELS);
        std::ofstream out = created(directory / "memory.csv");
        descartes_compat::println(out, "radius,output,device_live_bytes,device_reserved_bytes,host_result_bytes,device_limit_bytes,root,words");
        std::ranges::for_each(std::views::iota(std::size_t{1}, radius + 1), [out = std::ref(out), root = std::cref(root), limit = limit](std::size_t d) {
            const int words = ball::required_words(root.get(), d);
            const ball::ball_layout layout = ball::with_width(words, [root = root, d = d]<int W>() {
                return ball::ball_layout{d, ball::descent(*ball::encoded<W>(root.get()), d)};
            });
            std::ranges::for_each(KINDS, [out = out, layout = std::cref(layout), words = words, d = d, limit = limit,
                                            root = root_text(root.get())](ball::result_kind kind) {
                const auto counts = memory_bytes_of(layout.get(), words, kind);
                descartes_compat::println(out.get(), "{},{},{},{},{},{},\"{}\",{}", d, name_of(kind), counts.device_live,
                    counts.device_reserved, counts.host_result, limit, root, words);
            });
        });
        out.close();
    }

}
