#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/structure.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::exact;
    using descartes_test::input;
    using descartes_test::inputs;
    using descartes_test::registration;

    [[nodiscard]] std::vector<ball::layer_structure> structure_of(const ball::exact_quadruple& b0, std::size_t radius)
    {
        return ball::with_width(ball::required_words(b0, radius), [b0 = std::cref(b0), radius = radius]<int W>() {
            std::vector<ball::record<W>> storage(ball::entries_of(*ball::encoded<W>(b0.get()), radius));
            std::vector<ball::layer_structure> layers;
            ball::layer_structure_of<W>(b0.get(), radius, storage, std::back_inserter(layers));
            return layers;
        });
    }

    ball::ball_layout layout_of(const ball::exact_quadruple& b0, std::size_t radius)
    {
        return ball::with_width(ball::required_words(b0, radius), [b0 = std::cref(b0), radius = radius]<int W>() {
            return ball::ball_layout{radius, ball::descent(*ball::encoded<W>(b0.get()), radius)};
        });
    }

    const registration magnitude_bits_of_words{"magnitude_bits is the bit length of |z|", [](checks& check) {
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>::of(0)), 0);
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>::of(1)), 1);
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>::of(-1)), 1);
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>::of(255)), 8);
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>::of(-256)), 9);
        // -2^63, whose magnitude does not fit the signed range, is read unsigned.
        check.equal(ball::magnitude_bits(ball::fixed_integer<1>{{ball::word{1} << 63}}), 64);
        check.equal(ball::magnitude_bits(ball::fixed_integer<2>{{0, 1}}), 65);
        check.equal(ball::magnitude_bits(-ball::fixed_integer<2>{{0, 1}}), 65);
    }};

    const registration structure_follows_the_layout{"every layer has |L_l|, h_l |L_l| and its bits within the bound", [](checks& check) {
        std::ranges::for_each(inputs(), [check = std::ref(check)](const input& entry) {
            const std::vector<ball::layer_structure> layers = structure_of(entry.b0, entry.radius);
            const ball::ball_layout layout = layout_of(entry.b0, entry.radius);
            check.get().equal(layers.size(), entry.radius + 1);
            check.get().expect(std::ranges::all_of(layers,
                                   [layout = std::cref(layout)](const ball::layer_structure& layer) {
                                       return layer.entries == layout.get().layer_size(layer.layer)
                                           && layer.tier_width == layout.get().candidates(layer.layer) && layer.entries <= layer.word_bound
                                           && layer.max_bits <= layer.bits_bound;
                                   }),
                entry.name);
            check.get().equal(std::ranges::fold_left(layers | std::views::transform(&ball::layer_structure::entries), std::size_t{0}, std::plus<>{}),
                layout.entries());
        });
    }};

    const registration structure_of_the_example{"(-1, 2, 2, 3) has 2, 4 and 6 bits in layers 0-2, against 3, 5 and 8", [](checks& check) {
        const std::vector<ball::layer_structure> layers = structure_of(exact(-1, 2, 2, 3), 2);
        check.equal(layers[1].entries, std::size_t{3});
        check.equal(layers[2].entries, std::size_t{9});
        check.equal(layers[2].tier_width, std::size_t{27});
        check.equal(layers[2].word_bound, std::size_t{12});
        check.equal(layers[0].max_bits, 2);
        check.equal(layers[1].max_bits, 4);
        check.equal(layers[2].max_bits, 6);
        check.equal(layers[0].bits_bound, 3);
        check.equal(layers[1].bits_bound, 5);
        check.equal(layers[2].bits_bound, 8);
    }};

    const registration scaling_keeps_the_layers{"10^32 b0 has the layer sizes of b0 and 106 or 107 more bits", [](checks& check) {
        const ball::exact_quadruple b0 = exact(-3, 5, 8, 8);
        const std::vector<ball::layer_structure> plain = structure_of(b0, 5);
        const std::vector<ball::layer_structure> scaled = structure_of(ball::scaled(b0, ball::power(ball::big_integer{10}, 32)), 5);
        check.expect(std::ranges::equal(plain, scaled, {}, &ball::layer_structure::entries, &ball::layer_structure::entries), "the sizes");
        check.expect(std::ranges::all_of(std::views::zip(plain, scaled),
                         [](std::tuple<const ball::layer_structure&, const ball::layer_structure&> pair) {
                             const int extra = std::get<1>(pair).max_bits - std::get<0>(pair).max_bits;
                             return extra == 106 || extra == 107;
                         }),
            "the bits");
    }};

    const registration graph_of_the_example{"the graph of (-1, 2, 2, 3) at d = 3 has every computation and record once", [](checks& check) {
        const ball::quadruple<1> b0 = *ball::encoded<1>(exact(-1, 2, 2, 3));
        std::vector<ball::record<1>> records(ball::entries_of(b0, 3));
        (void)ball::build_ball(b0, 3, records);
        const ball::ball_layout layout{3, ball::descent(b0, 3)};
        std::vector<ball::graph_vertex> vertices;
        std::vector<ball::graph_arc> arcs;
        ball::information_graph<1>(layout, records, std::back_inserter(vertices), std::back_inserter(arcs));
        const auto count = [vertices = std::cref(vertices)](ball::vertex_kind kind) {
            return std::ranges::count(vertices.get(), kind, &ball::graph_vertex::kind);
        };
        check.equal(count(ball::vertex_kind::INPUT), std::ptrdiff_t{1});
        check.equal(count(ball::vertex_kind::OUTPUT), std::ptrdiff_t{40});
        check.equal(count(ball::vertex_kind::CANDIDATE), std::ptrdiff_t{39});
        check.equal(count(ball::vertex_kind::REPEAT), std::ptrdiff_t{1});
        check.equal(arcs.size(), std::size_t{80});
        // Each record after the root is written by one computation, whose label is the record's.
        check.expect(std::ranges::all_of(arcs | std::views::filter([](const ball::graph_arc& arc) {
            return arc.target.kind == ball::vertex_kind::OUTPUT && arc.target.layer > 0;
        }),
                         [arcs = std::cref(arcs), layout = std::cref(layout), records = std::cref(records)](const ball::graph_arc& written) {
                             const std::ranges::borrowed_iterator_t<const std::vector<ball::graph_arc>&> into = std::ranges::find(
                                 arcs.get(), written.source, &ball::graph_arc::target);
                             return written.source.kind == ball::vertex_kind::CANDIDATE && into != arcs.get().end()
                                 && into->label
                                 == static_cast<int>(records.get()[layout.get().layer_start(written.target.layer) + written.target.number].label);
                         }),
            "labels of the written records");
    }};

    const registration memory_of_the_numeric_example{"memory at d = 16 is that of the numeric example of section A3", [](checks& check) {
        const ball::ball_layout layout = layout_of(exact(-3, 5, 8, 8), 16);
        const ball::memory_words full = ball::memory_of(layout, 1, ball::result_kind::RECORDS);
        const ball::memory_words coordinate = ball::memory_of(layout, 1, ball::result_kind::DELTAS);
        check.equal(full.device_live * sizeof(ball::word), std::size_t{4'285'540'224});
        check.equal(full.device_reserved * sizeof(ball::word), std::size_t{6'428'310'336});
        check.equal(full.host_result * sizeof(ball::word), std::size_t{4'821'232'696});
        check.equal(coordinate.device_live * sizeof(ball::word), std::size_t{3'520'265'184});
        check.equal(coordinate.device_reserved * sizeof(ball::word), std::size_t{5'050'815'264});
        check.equal(coordinate.host_result * sizeof(ball::word), std::size_t{688'747'552});
    }};

    const registration no_device_frontiers_for_radius_zero{"radius zero has host output and no CUDA layer allocations", [](checks& check) {
        const ball::ball_layout layout{0, {}};
        const auto full = ball::memory_of(layout, 2, ball::result_kind::RECORDS);
        const auto coordinate = ball::memory_of(layout, 2, ball::result_kind::DELTAS);
        check.equal(full.device_live, std::size_t{0});
        check.equal(full.device_reserved, std::size_t{0});
        check.equal(full.host_result, std::size_t{11});
        check.equal(coordinate.device_live, std::size_t{0});
        check.equal(coordinate.device_reserved, std::size_t{0});
        check.equal(coordinate.host_result, std::size_t{8});
    }};
} // namespace
