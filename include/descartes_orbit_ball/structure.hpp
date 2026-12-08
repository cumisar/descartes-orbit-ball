#ifndef DESCARTES_ORBIT_BALL_STRUCTURE_HPP
#define DESCARTES_ORBIT_BALL_STRUCTURE_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

// The exact facts the plots draw without any run (benchmarks/plots.md): the structure of a ball
// layer by layer (W2, W3), its information graph (W1) and the memory of the program for a GPU (R8).
namespace descartes_orbit_ball
{
    // One layer l of B_d: |L_l| and the width h_l |L_l| of its tier (theorem M2), the bound
    // 4 * 3^(l-1) on the reflection words of length l without a label twice in a row (1 at l = 0),
    // the bit length of the largest |coordinate| of its quadruples, and the bit length of the
    // bound gamma^l |sigma(b0)| / sqrt 2 on them (lemma M7), eta + 1 of lemma 9 of test_generation.
    struct [[nodiscard]] layer_structure
    {
        std::size_t layer;
        std::size_t entries;
        std::size_t tier_width;
        std::size_t word_bound;
        int max_bits;
        int bits_bound;
    };

    // The bit length of the largest |coordinate| of a quadruple.
    template<int W>
    [[nodiscard]] constexpr int magnitude_bits(const quadruple<W>& c) noexcept
    {
        return std::ranges::max(c | std::views::transform([](const fixed_integer<W>& coordinate) { return magnitude_bits(coordinate); }));
    }

    // The structure of every layer 0..d of the ball of a nonzero b0, written to out in layer order.
    // The ball is built into the caller's storage of at least m records (sequential.hpp), from
    // which the coordinates are read; b0 must lie in I_W at radius d.
    template<int W, std::ranges::random_access_range Storage, std::output_iterator<const layer_structure&> Out>
        requires std::ranges::sized_range<Storage> && std::same_as<std::ranges::range_value_t<Storage>, record<W>>
    Out layer_structure_of(const exact_quadruple& b0, std::size_t radius, Storage&& storage, Out out)
    {
        const std::optional<quadruple<W>> root = encoded<W>(b0);
        if (!root || *root == quadruple<W>{})
            throw std::invalid_argument{"the structure needs a nonzero b0 in I_W"};
        const std::random_access_iterator auto first = std::ranges::begin(storage);
        (void)build_ball(*root, radius, storage);
        const ball_layout layout{radius, descent(*root, radius)};
        return std::ranges::transform(std::views::iota(std::size_t{0}, radius + 1), std::move(out),
            [b0 = std::cref(b0), layout = std::cref(layout), first = first](std::size_t layer) {
                const std::ranges::subrange records{first + static_cast<std::ptrdiff_t>(layout.get().layer_start(layer)),
                    first + static_cast<std::ptrdiff_t>(layout.get().layer_start(layer) + layout.get().layer_size(layer))};
                return layer_structure{layer, layout.get().layer_size(layer), layout.get().candidates(layer),
                    layer == 0 ? 1 : 4 * power_of_three(layer - 1),
                    std::ranges::max(records | std::views::transform([](const record<W>& entry) { return magnitude_bits(entry.coordinates); })),
                    static_cast<int>(magnitude_exponent(b0.get(), layer) + 1)};
            }).out;
    }

    // A vertex of the information graph of the layered program (section 1.7 of the article):
    // the input b0, the computation of candidate g of layer l (new or not), and the record of
    // layer l at its position. INPUT has layer and number 0.
    enum class vertex_kind
    {
        INPUT,
        CANDIDATE,
        REPEAT,
        OUTPUT,
    };

    struct [[nodiscard]] graph_vertex
    {
        vertex_kind kind;
        std::size_t layer;
        std::size_t number;

        [[nodiscard]] constexpr bool operator==(const graph_vertex& other) const = default;
    };

    inline constexpr graph_vertex INPUT_VERTEX{vertex_kind::INPUT, 0, 0};

    // An arc: the record the source wrote (b0 for INPUT) is an argument of a candidate computation
    // with that reflection label, or a candidate computation (b0 for the root) writes a record,
    // which has no label.
    struct [[nodiscard]] graph_arc
    {
        graph_vertex source;
        graph_vertex target;
        std::optional<int> label;
    };

    // The vertices and arcs of the candidate computations of B_d for a nonzero b0 whose records
    // the caller has built (build_ball), layer by layer and in candidate order. The descent, the
    // layer sizes and the layer constants every computation reads are not drawn.
    template<int W, std::output_iterator<const graph_vertex&> Vertices, std::output_iterator<const graph_arc&> Arcs>
    void information_graph(const ball_layout& layout, std::span<const record<W>> records, Vertices vertices, Arcs arcs)
    {
        *vertices++ = INPUT_VERTEX;
        *vertices++ = graph_vertex{vertex_kind::OUTPUT, 0, 0};
        *arcs++ = graph_arc{INPUT_VERTEX, graph_vertex{vertex_kind::OUTPUT, 0, 0}, std::nullopt};
        // In order: vertices of a layer follow its records' candidates.
        std::ranges::for_each(std::views::iota(std::size_t{0}, layout.radius()),
            [layout = std::cref(layout), records = records, vertices = std::ref(vertices), arcs = std::ref(arcs)](std::size_t layer) {
                const std::size_t fanout_of_layer = static_cast<std::size_t>(fanout(layer));
                std::ranges::for_each(std::views::iota(std::size_t{0}, layout.get().candidates(layer)),
                    [layout = layout, records = records, vertices = vertices, arcs = arcs, layer = layer, fanout_of_layer = fanout_of_layer](
                        std::size_t candidate) {
                        const std::size_t parent = candidate / fanout_of_layer;
                        const int label = reflection_label(static_cast<int>(candidate % fanout_of_layer),
                            static_cast<int>(records[layout.get().layer_start(layer) + parent].label));
                        const bool fresh = !std::ranges::binary_search(layout.get().excluded(layer), candidate);
                        const graph_vertex computation{fresh ? vertex_kind::CANDIDATE : vertex_kind::REPEAT, layer, candidate};
                        const graph_vertex source = layer == 0 ? INPUT_VERTEX
                                                               : graph_vertex{vertex_kind::CANDIDATE, layer - 1, layout.get().candidate(layer - 1, parent)};
                        *vertices.get()++ = computation;
                        *arcs.get()++ = graph_arc{source, computation, label};
                        if (!fresh)
                            return;
                        const graph_vertex written{vertex_kind::OUTPUT, layer + 1, layout.get().position(layer, candidate)};
                        *vertices.get()++ = written;
                        *arcs.get()++ = graph_arc{computation, written, std::nullopt};
                    });
            });
    }

    // Theorem A5 counts populated slots. The CUDA implementation reserves two slots of
    // capacity |L_d|, even though the older frontier uses only |L_{d-1}| of those entries.
    // Neither device count includes the context, allocator overhead or retained pool blocks.
    template<typename Integer>
    struct [[nodiscard]] memory_counts
    {
        Integer device_live;
        Integer device_reserved;
        Integer host_result;
    };

    using memory_words = memory_counts<std::size_t>;

    namespace detail
    {
        template<typename Count>
        constexpr auto memory_totals(const ball_layout& layout, int words, result_kind kind, Count count)
            -> memory_counts<std::remove_cvref_t<decltype(count(std::size_t{}))>>
        {
            const std::size_t radius = layout.radius();
            const auto width = count(static_cast<std::size_t>(words));
            const auto newest = count(layout.layer_size(radius));
            const auto entries = count(layout.entries());
            const bool full = kind == result_kind::RECORDS;
            const auto host = full ? entries * (4 * width + 3) : (entries + 3) * width;
            // Builders do not create a layer pair for the zero orbit or at radius zero.
            if (radius == 0)
                return {count(0), count(0), host};
            const auto stride = 4 * width + (full ? 3 : 1);
            const auto deltas = full ? count(0) : newest * width;
            return {(newest + count(layout.layer_size(radius - 1))) * stride + deltas,
                2 * newest * stride + deltas, host};
        }
    } // namespace detail

    // The resulting word counts must fit std::size_t.
    constexpr memory_words memory_of(const ball_layout& layout, int words, result_kind kind) noexcept
    {
        return detail::memory_totals(layout, words, kind, std::identity{});
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_STRUCTURE_HPP
