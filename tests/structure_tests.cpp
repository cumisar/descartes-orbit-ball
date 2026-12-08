#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "oracle.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <string>
#include <tuple>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::exact;
    using descartes_test::input;
    using descartes_test::inputs;
    using descartes_test::oracle_record;
    using descartes_test::registration;

    // The layout of an input from descent in its width W.
    ball::ball_layout layout_of(const input& entry)
    {
        return ball::with_width(ball::required_words(entry.b0, entry.radius), [entry = std::cref(entry)]<int W>() {
            return ball::ball_layout{entry.get().radius, ball::descent(*ball::encoded<W>(entry.get().b0), entry.get().radius)};
        });
    }

    [[nodiscard]] std::ranges::iota_view<std::size_t, std::size_t> layers_of(const ball::ball_layout& layout)
    {
        return std::views::iota(std::size_t{0}, layout.radius() + 1);
    }

    const registration descent_finds_the_special_layer{"descent finds l_* and omega", [](checks& check) {
        std::ranges::for_each(inputs(), [check = std::ref(check)](const input& entry) {
            const ball::ball_layout layout = layout_of(entry);
            check.get().expect(layout.special_layer() == entry.special_layer, entry.name + ": l_*");
            check.get().equal(layout.fixed_labels(), entry.fixed_labels);
            check.get().equal(entry.special_layer ? layout.excluded(*entry.special_layer).size() : std::size_t{0},
                static_cast<std::size_t>(entry.fixed_labels));
        });
    }};

    const registration excluded_candidates_of_the_controls{"E holds the fixed labels' candidate numbers", [](checks& check) {
        // At the root (beta = 0, excluded label 4) a fixed label j has candidate number j.
        const ball::descent_result integral = ball::descent(*ball::encoded<1>(exact(-1, 2, 2, 3)), 3);
        check.expect(std::ranges::equal(integral.excluded.numbers(), std::array<std::size_t, 1>{3}), "E = {3}");
        const ball::descent_result flat = ball::descent(*ball::encoded<1>(exact(0, 0, 1, 1)), 3);
        check.expect(std::ranges::equal(flat.excluded.numbers(), std::array<std::size_t, 2>{2, 3}), "E = {2, 3}");
        check.expect(!ball::descent(*ball::encoded<1>(exact(0, 0, 1, 1)), 0).layer.has_value(),
            "descent of radius 0 looks at no layer");
    }};

    const registration layer_sizes_follow_theorem_m2{"layer sizes follow theorem M2", [](checks& check) {
        // m = (3^(d+1) - 1)/2 for (-1,2,2,3), 3^d for (0,0,1,1), 2 3^d - 1 for omega = 0 (theorem M2).
        const std::vector<input> all = inputs();
        check.equal(layout_of(all[0]).entries(), std::size_t{364});
        check.equal(layout_of(all[1]).entries(), std::size_t{243});
        check.equal(layout_of(all[2]).entries(), std::size_t{485});
        std::ranges::for_each(all, [check = std::ref(check)](const input& entry) {
            const std::vector<oracle_record> oracle = descartes_test::keyed_ball(entry.b0, entry.radius);
            const ball::ball_layout layout = layout_of(entry);
            const std::ranges::view auto counted = layers_of(layout)
                | std::views::transform([oracle = std::cref(oracle)](std::size_t layer) {
                      return static_cast<std::size_t>(std::ranges::count(oracle.get(), layer, &oracle_record::distance));
                  });
            const std::ranges::view auto sizes = layers_of(layout)
                | std::views::transform([layout = std::cref(layout)](std::size_t layer) { return layout.get().layer_size(layer); });
            check.get().equal(layout.entries(), oracle.size());
            check.get().expect(std::ranges::equal(sizes, counted), entry.name + ": |L_l| for every l");
        });
    }};

    const registration unrank_rebuilds_every_record{"unrank(l, q) is the record N_{a_l + q}", [](checks& check) {
        std::ranges::for_each(inputs(), [check = std::ref(check)](const input& entry) {
            const std::vector<oracle_record> oracle = descartes_test::keyed_ball(entry.b0, entry.radius);
            ball::with_width(ball::required_words(entry.b0, entry.radius),
                [check = check, entry = std::cref(entry), oracle = std::cref(oracle)]<int W>() {
                    const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                    const ball::ball_layout layout{entry.get().radius, ball::descent(b0, entry.get().radius)};
                    const std::vector<ball::record<W>> unranked = layers_of(layout)
                        | std::views::transform([layout = std::cref(layout), b0 = std::cref(b0)](std::size_t layer) {
                              return std::views::iota(std::size_t{0}, layout.get().layer_size(layer))
                                  | std::views::transform([layout = layout, b0 = b0, layer = layer](std::size_t position) {
                                        return ball::unrank(layout.get(), b0.get(), layer, position);
                                    });
                          })
                        | std::views::join | std::ranges::to<std::vector>();
                    const std::vector<ball::record<W>> expected = descartes_test::in_words<W>(oracle.get());
                    const auto [found, wanted] = std::ranges::mismatch(unranked, expected);
                    check.get().expect(found == unranked.end() && wanted == expected.end(),
                        entry.get().name + ": records agree up to " + std::to_string(std::ranges::distance(unranked.begin(), found)));
                });
        });
    }};

    const registration positions_invert_candidates{"xi_l numbers the new candidates of layer l in order", [](checks& check) {
        std::ranges::for_each(inputs(), [check = std::ref(check)](const input& entry) {
            const ball::ball_layout layout = layout_of(entry);
            std::ranges::for_each(std::views::iota(std::size_t{0}, entry.radius),
                [check = check, layout = std::cref(layout), name = std::cref(entry.name)](std::size_t layer) {
                    const std::vector<std::size_t> numbers = std::views::iota(std::size_t{0}, layout.get().layer_size(layer + 1))
                        | std::views::transform([layout = layout, layer = layer](std::size_t position) {
                              return layout.get().candidate(layer, position);
                          })
                        | std::ranges::to<std::vector>();
                    const std::size_t excluded = layout.get().excluded(layer).size();
                    check.get().expect(std::ranges::all_of(descartes_compat::enumerate(numbers),
                                           [layout = layout, layer = layer](std::tuple<std::ptrdiff_t, const std::size_t&> numbered) {
                                               const auto [position, number] = numbered;
                                               return layout.get().position(layer, number) == static_cast<std::size_t>(position);
                                           }),
                        name.get() + ": pi_l(xi_l(q)) = q");
                    check.get().expect(std::ranges::none_of(numbers, [layout = layout, layer = layer](std::size_t number) {
                        return std::ranges::contains(layout.get().excluded(layer), number);
                    }), name.get() + ": xi_l returns new candidates only");
                    check.get().expect(std::ranges::adjacent_find(numbers, std::ranges::greater_equal{}) == numbers.end(),
                        name.get() + ": xi_l increases");
                    check.get().equal(numbers.size() + excluded, layout.get().candidates(layer));
                    check.get().equal(layout.get().position(layer, layout.get().candidates(layer)), layout.get().layer_size(layer + 1));
                });
        });
    }};

    // The block of one process in every layer, as the distributed program computes them:
    // even blocks up to delta (step 10), children blocks after it (step 16).
    [[nodiscard]] std::vector<ball::index_block> blocks_of(
        const ball::ball_layout& layout, const ball::distribution& split, std::size_t rank)
    {
        const std::size_t delta = split.split_layer(layout);
        std::vector<ball::index_block> blocks = std::views::iota(std::size_t{0}, delta + 1)
            | std::views::transform([layout = std::cref(layout), split = std::cref(split), rank = rank](std::size_t layer) {
                  return split.get().initial_block(layout.get(), layer, rank);
              })
            | std::ranges::to<std::vector>();
        std::ranges::for_each(std::views::iota(delta, layout.radius()), [blocks = std::ref(blocks), layout = std::cref(layout)](std::size_t layer) {
            blocks.get().push_back(ball::children_block(layout.get(), layer, blocks.get().back()));
        });
        return blocks;
    }

    // The blocks of every process, each a block per layer.
    [[nodiscard]] std::vector<std::vector<ball::index_block>> all_blocks(
        const ball::ball_layout& layout, const ball::distribution& split)
    {
        return std::views::iota(std::size_t{0}, split.processes())
            | std::views::transform([layout = std::cref(layout), split = std::cref(split)](std::size_t rank) {
                  return blocks_of(layout.get(), split.get(), rank);
              })
            | std::ranges::to<std::vector>();
    }

    const registration blocks_partition_and_keep_descendants{"blocks partition every layer and hold their descendants",
        [](checks& check) {
            const std::vector<input> all = inputs();
            const input& entry = all[3];
            const std::vector<oracle_record> oracle = descartes_test::keyed_ball(entry.b0, entry.radius);
            const ball::ball_layout layout = layout_of(entry);
            const std::array<std::size_t, 5> process_counts{1, 2, 3, 5, 40};
            const std::array<std::size_t, 3> balances{1, 2, 4};
            std::ranges::for_each(descartes_compat::cartesian_product(process_counts, balances),
                [check = std::ref(check), layout = std::cref(layout), oracle = std::cref(oracle)](
                    std::tuple<const std::size_t&, const std::size_t&> parameters) {
                    const ball::distribution split{std::get<0>(parameters), std::get<1>(parameters)};
                    const std::vector<std::vector<ball::index_block>> blocks = all_blocks(layout.get(), split);
                    const std::predicate<std::size_t> auto partitioned = [blocks = std::cref(blocks), layout = layout](std::size_t layer) {
                        const std::ranges::view auto in_layer = blocks.get()
                            | std::views::transform([layer = layer](const std::vector<ball::index_block>& owned) { return owned[layer]; });
                        return in_layer.front().begin == 0 && in_layer.back().end == layout.get().layer_size(layer)
                            && std::ranges::all_of(std::views::zip(in_layer, in_layer | std::views::drop(1)),
                                [](std::tuple<ball::index_block, ball::index_block> neighbours) {
                                    return std::get<0>(neighbours).end == std::get<1>(neighbours).begin;
                                });
                    };
                    check.get().expect(std::ranges::all_of(layers_of(layout.get()), partitioned), "blocks partition each layer");
                    // Lemma M12: the parent of a record past layer delta lies in its process's block.
                    const std::size_t delta = split.split_layer(layout.get());
                    const std::predicate<std::size_t> auto parent_with_child = [blocks = std::cref(blocks), layout = layout,
                                                                                 oracle = oracle](std::size_t index) {
                        const std::size_t layer = oracle.get()[index].distance;
                        const std::size_t position = index - layout.get().layer_start(layer);
                        const std::size_t parent_position = *oracle.get()[index].parent - layout.get().layer_start(layer - 1);
                        const std::input_iterator auto owner = std::ranges::find_if(blocks.get(),
                            [layer = layer, position = position](const std::vector<ball::index_block>& owned) {
                                return owned[layer].begin <= position && position < owned[layer].end;
                            });
                        return owner != blocks.get().end() && (*owner)[layer - 1].begin <= parent_position
                            && parent_position < (*owner)[layer - 1].end;
                    };
                    check.get().expect(std::ranges::all_of(std::views::iota(layout.get().layer_start(delta + 1), layout.get().entries()),
                                           parent_with_child),
                        "the parent lies in the same process");
                });
        }};

    const registration even_blocks_of_the_partition_lemma{"even blocks have sizes floor(M/P) or ceil(M/P)", [](checks& check) {
        check.equal(ball::even_block(10, 4, 0), ball::index_block{0, 3});
        check.equal(ball::even_block(10, 4, 1), ball::index_block{3, 6});
        check.equal(ball::even_block(10, 4, 2), ball::index_block{6, 8});
        check.equal(ball::even_block(10, 4, 3), ball::index_block{8, 10});
        check.equal(ball::even_block(2, 4, 3), ball::index_block{2, 2});
    }};
} // namespace
