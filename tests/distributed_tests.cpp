#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/distributed.hpp"
#include "descartes_orbit_ball/distributed_gather.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/process_group.hpp"
#include "descartes_orbit_ball/reference_device.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "sequential_results.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <vector>

// The distributed program without message passing: every process's part runs here in turn,
// and placing each block at its layer's position is what the per-layer gather does.
namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::input;
    using descartes_test::registration;

    constexpr std::array<std::size_t, 4> PROCESS_COUNTS{1, 2, 3, 7};
    constexpr std::array<std::size_t, 2> BALANCES{1, 4};

    // Every process's records placed by layer and rank, as process 0 gathers them.
    template<int W>
    [[nodiscard]] std::vector<ball::record<W>> assembled_records(const ball::quadruple<W>& b0, std::size_t radius, const ball::distribution& split)
    {
        std::vector<ball::record<W>> all(ball::entries_of(b0, radius));
        if (b0 == ball::quadruple<W>{})
        {
            ball::reference_device device;
            ball::build_process_ball(device, b0, radius, split, 0, all);
            return all;
        }
        const ball::ball_layout layout{radius, ball::descent(b0, radius)};
        std::ranges::for_each(std::views::iota(std::size_t{0}, split.processes()),
            [all = std::span{all}, b0 = std::cref(b0), radius = radius, split = std::cref(split), layout = std::cref(layout)](std::size_t rank) {
                ball::reference_device device;
                std::vector<ball::record<W>> local(ball::process_entries(b0.get(), radius, split.get(), rank));
                ball::build_process_ball(device, b0.get(), radius, split.get(), rank, local);
                const ball::process_layout where{layout.get(), split.get(), rank};
                std::ranges::for_each(std::views::iota(std::size_t{0}, radius + 1),
                    [all = all, local = std::span{local}, where = std::cref(where), layout = layout](std::size_t layer) {
                        const ball::index_block block = where.get().block(layer);
                        std::ranges::copy(local.subspan(where.get().offset(layer), block.size()),
                            all.begin() + static_cast<std::ptrdiff_t>(layout.get().layer_start(layer) + block.begin));
                    });
            });
        return all;
    }

    const registration blocks_assemble_the_records{"the processes' blocks, placed by layer and rank, are (N_i) (theorem M5)",
        [](checks& check) {
            std::ranges::for_each(descartes_compat::cartesian_product(descartes_test::with_zero_orbit(), PROCESS_COUNTS, BALANCES),
                [check = std::ref(check)](std::tuple<const input&, const std::size_t&, const std::size_t&> parameters) {
                    const auto& [entry, processes, balance] = parameters;
                    ball::with_width(ball::required_words(entry.b0, entry.radius),
                        [check = check, entry = std::cref(entry), split = ball::distribution{processes, balance}]<int W>() {
                            const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                            check.get().expect(assembled_records(b0, entry.get().radius, split)
                                    == descartes_test::sequential_records(b0, entry.get().radius),
                                entry.get().name + ": P = " + std::to_string(split.processes()));
                        });
                });
        }};

    const registration one_process_gathers_alone{"one process without message passing gathers (N_i) and delta_i", [](checks& check) {
        std::ranges::for_each(descartes_test::with_zero_orbit(), [check = std::ref(check)](const input& entry) {
            ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, entry = std::cref(entry)]<int W>() {
                const ball::single_process alone;
                const ball::quadruple<W> b0 =
                    ball::broadcast_input(alone, ball::input_message::of(*ball::encoded<W>(entry.get().b0), entry.get().radius)).template root<W>();
                const std::size_t radius = entry.get().radius;
                const ball::distribution split{1, 1};
                ball::reference_device device;
                std::vector<ball::record<W>> local(ball::process_entries(b0, radius, split, 0));
                ball::build_process_ball(device, b0, radius, split, 0, local);
                std::vector<ball::record<W>> all(local.size());
                ball::gather_ball<W>(alone, b0, radius, split, local, all);
                check.get().expect(all == descartes_test::sequential_records(b0, radius), entry.get().name + ": (N_i)");
                std::vector<ball::fixed_integer<W>> deltas;
                ball::build_process_deltas(device, b0, radius, split, 0, std::back_inserter(deltas));
                std::vector<ball::fixed_integer<W>> gathered(deltas.size());
                ball::gather_deltas<W>(alone, b0, radius, split, deltas, gathered);
                check.get().expect(gathered == descartes_test::sequential_deltas(b0, radius), entry.get().name + ": delta_i");
            });
        });
    }};

    const registration process_deltas_assemble{"the processes' deltas, placed by layer and rank, are delta_i (section A3.4)",
        [](checks& check) {
            std::ranges::for_each(descartes_compat::cartesian_product(descartes_test::inputs(), PROCESS_COUNTS),
                [check = std::ref(check)](std::tuple<const input&, const std::size_t&> parameters) {
                    const auto& [entry, processes] = parameters;
                    ball::with_width(ball::required_words(entry.b0, entry.radius),
                        [check = check, entry = std::cref(entry), split = ball::distribution{processes, 2}]<int W>() {
                            const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                            const std::size_t radius = entry.get().radius;
                            const ball::ball_layout layout{radius, ball::descent(b0, radius)};
                            std::vector<ball::fixed_integer<W>> all(layout.entries() - 1);
                            std::ranges::for_each(std::views::iota(std::size_t{0}, split.processes()),
                                [all = std::span{all}, b0 = b0, radius = radius, split = split, layout = std::cref(layout)](std::size_t rank) {
                                    ball::reference_device device;
                                    std::vector<ball::fixed_integer<W>> local;
                                    ball::build_process_deltas(device, b0, radius, split, rank, std::back_inserter(local));
                                    const ball::process_layout where{layout.get(), split, rank};
                                    std::ranges::for_each(std::views::iota(std::size_t{1}, radius + 1),
                                        [all = all, local = std::span{local}, where = std::cref(where), layout = layout](std::size_t layer) {
                                            const ball::index_block block = where.get().block(layer);
                                            std::ranges::copy(local.subspan(where.get().offset(layer) - where.get().block(0).size(), block.size()),
                                                all.begin() + static_cast<std::ptrdiff_t>(layout.get().layer_start(layer) - 1 + block.begin));
                                        });
                                });
                            check.get().expect(all == descartes_test::sequential_deltas(b0, radius),
                                entry.get().name + ": P = " + std::to_string(split.processes()));
                        });
                });
        }};
} // namespace
