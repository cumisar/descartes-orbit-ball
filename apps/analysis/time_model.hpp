#ifndef DESCARTES_APPS_TIME_MODEL_HPP
#define DESCARTES_APPS_TIME_MODEL_HPP

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>

// Temporary implementation, see MVP_STATUS.md. Recovered from the preserved prototype.
// The time model of parallel_analysis section 1 evaluated for one input: the bounds of
// theorems A4 (the program for a GPU) and A7 (the distributed program) and the time of the
// sequential program (theorem A1), from operation counts and the rates descartes_calibrate
// measures.
//
// Operations are word steps: one 64-bit word of a W-word addition, subtraction or comparison,
// one written word (as the lower bound of theorem A4 counts writes), or one operation on a
// number. The counts are those of the code: sequential.hpp, kernel.hpp, descent.hpp, layout.hpp.
namespace descartes_orbit_ball
{
    // Rates of the CPU model and the GPU model of section A1, measured by microbenchmarks that do
    // not run the programs: seconds per word step on one core; word steps per second with every
    // work item busy (r_dev) and along one dependent chain (r_1); bytes per second read or written
    // in device memory (B_dev); the time of one kernel launch (lambda_k); the latency (alpha_x) and
    // the bandwidth (B_x) of host-device copies; the work items of a subgroup (kappa).
    struct cpu_rates
    {
        double step_seconds;
    };

    struct device_rates
    {
        double steps_per_second;
        double chain_steps_per_second;
        double memory_bytes_per_second;
        double launch_seconds;
        double transfer_latency_seconds;
        double transfer_bytes_per_second;
        std::size_t subgroup_size;
    };

    // The network model of section A1 for P processes: a collective takes lambda(P) + y/b.
    struct network_rates
    {
        double latency_seconds;
        double bytes_per_second;
    };

    // The bounds of a program on one input; the prediction is the upper bound, and the cap on the
    // speedup over the sequential program is T_seq over the lower bound.
    struct [[nodiscard]] time_bounds
    {
        double lower_seconds;
        double upper_seconds;
        double speedup_cap;
    };

    // The operations on numbers of one kernel iteration: i and s, the label j(s, e), the position
    // pi_l(g) with |E| <= 2 comparisons, and the output index (steps 13-15 of section M7).
    inline constexpr std::size_t INDEX_STEPS = 8;
    // Bytes of a word.
    inline constexpr std::size_t WORD_BYTES = sizeof(word);

    // Words of an entry of a layer: a record, or a quadruple with its excluded label.
    [[nodiscard]] constexpr std::size_t entry_words(std::size_t words, result_kind kind) noexcept
    {
        return kind == result_kind::RECORDS ? 4 * words + 3 : 4 * words + 1;
    }

    // Words a new candidate writes: its record, or its quadruple, label and replaced coordinate.
    [[nodiscard]] constexpr std::size_t written_words(std::size_t words, result_kind kind) noexcept
    {
        return kind == result_kind::RECORDS ? 4 * words + 3 : 5 * words + 1;
    }

    // One kernel iteration: the new coordinate 2 sigma - 3 c_j from the four coordinates (six
    // W-word additions and subtractions), the comparison with c_j, the index work and, for a new
    // candidate, the write.
    [[nodiscard]] constexpr std::size_t iteration_steps(std::size_t words, result_kind kind, bool fresh) noexcept
    {
        return 7 * words + INDEX_STEPS + (fresh ? written_words(words, kind) : 0);
    }

    // The descent of section M7 for at most d steps: sigma, four new coordinates, four fixed-label
    // tests, the decreasing test and the update (24W per step); then the layer sizes and their
    // starts, two operations per layer.
    [[nodiscard]] constexpr std::size_t preparation_steps(std::size_t words, std::size_t radius) noexcept
    {
        return 24 * words * radius + 2 * (radius + 1);
    }

    // unrank(l, q) of section M8: one step up per layer, then l reflections (sigma and the new
    // coordinate, 6W) from b0 and the record's write.
    [[nodiscard]] constexpr std::size_t unrank_steps(std::size_t words, std::size_t layer) noexcept
    {
        return layer * (6 * words + 4) + 4 * words + 3;
    }

    // The sequential program (sections M5 and A3): sigma (3W) for every record of layers < d, the
    // new coordinate (3W) and the comparison (W) for every candidate, and the writes: the m records,
    // or the root's queue entry and, for every new record, its queue entry and its delta.
    [[nodiscard]] constexpr double sequential_steps(const ball_layout& layout, std::size_t words, result_kind kind) noexcept
    {
        const std::size_t radius = layout.radius();
        const std::size_t expanded = layout.layer_start(radius);
        const std::size_t candidates = std::ranges::fold_left(std::views::iota(std::size_t{0}, radius)
                | std::views::transform([layout = std::cref(layout)](std::size_t layer) { return layout.get().candidates(layer); }),
            std::size_t{0}, std::plus<>{});
        const double writes = kind == result_kind::RECORDS ? static_cast<double>(layout.entries()) * (4 * words + 3)
            : (4 * words + 1) + static_cast<double>(layout.entries() - 1) * (5 * words + 1);
        return 3.0 * words * expanded + 4.0 * words * candidates + writes;
    }

    [[nodiscard]] constexpr double sequential_seconds(const ball_layout& layout, std::size_t words, result_kind kind, const cpu_rates& cpu) noexcept
    {
        return static_cast<double>(sequential_steps(layout, words, kind)) * cpu.step_seconds;
    }

    namespace detail
    {
        // The kernels of a run on one device: their operations W, the operations of their greedy
        // subgroups sum kappa ceil(n/kappa) w, the sum of their longest iterations C^, the bytes
        // they read and write Q, and their number.
        struct kernel_totals
        {
            double operations = 0;
            double minimum_operations = 0;
            double subgroup_operations = 0;
            double longest_iterations = 0;
            double minimum_chain = 0;
            double memory_bytes = 0;
            double minimum_memory_bytes = 0;
            std::size_t launches = 0;
        };

        // One kernel of n iterations of which `fresh` write, reading `parameters` words besides the parent.
        constexpr kernel_totals with_kernel(kernel_totals totals, std::size_t words, result_kind kind, std::size_t iterations,
            std::size_t fresh, std::size_t parameters, std::size_t subgroup) noexcept
        {
            const std::size_t longest = iteration_steps(words, kind, true);
            const std::size_t subgroups = (iterations + subgroup - 1) / subgroup;
            totals.operations += static_cast<double>(fresh) * longest + static_cast<double>(iterations - fresh) * iteration_steps(words, kind, false);
            totals.minimum_operations += static_cast<double>(fresh) * written_words(words, kind);
            totals.subgroup_operations += static_cast<double>(subgroup) * subgroups * longest;
            totals.longest_iterations += static_cast<double>(longest);
            totals.minimum_chain += iterations == 0 ? 0 : 6.0 * words;
            totals.memory_bytes += WORD_BYTES * (static_cast<double>(iterations) * (4 * words + 1 + parameters) + static_cast<double>(fresh) * written_words(words, kind));
            totals.minimum_memory_bytes += WORD_BYTES * (static_cast<double>(iterations) * (4 * words + 1) + static_cast<double>(fresh) * written_words(words, kind));
            ++totals.launches;
            return totals;
        }

        // The bounds of theorems A4 and A7 for one device's share: lower uses the slowest of the
        // three rates, upper adds them (the greedy schedule of the assumption on kernel execution).
        [[nodiscard]] constexpr double kernel_lower(const kernel_totals& kernels, const device_rates& device) noexcept
        {
            // Only compulsory writes and the arithmetic chain may enter the lower estimate.
            // An upper count of comparisons/parameter reads is not a lower time bound.
            return std::max({kernels.minimum_operations / device.steps_per_second, kernels.minimum_chain / device.chain_steps_per_second,
                kernels.minimum_memory_bytes / device.memory_bytes_per_second});
        }

        [[nodiscard]] constexpr double kernel_upper(const kernel_totals& kernels, const device_rates& device) noexcept
        {
            return kernels.subgroup_operations / device.steps_per_second + kernels.longest_iterations / device.chain_steps_per_second
                + kernels.memory_bytes / device.memory_bytes_per_second;
        }
    } // namespace detail

    // Theorem A4 for the program for a GPU (section M7) or its one-coordinate form (A3.3); none for
    // the zero orbit or d = 0, which the theorem leaves out.
    [[nodiscard]] constexpr std::optional<time_bounds> gpu_bounds(const ball_layout& layout, std::size_t words, result_kind kind,
        const cpu_rates& cpu, const device_rates& device) noexcept
    {
        const std::size_t radius = layout.radius();
        if (radius == 0)
            return std::nullopt;
        // Parameters an iteration reads besides its parent: h, l, a, l_* and E, or h, l, l_* and E.
        const std::size_t parameters = kind == result_kind::RECORDS ? 6 : 5;
        const detail::kernel_totals kernels = std::ranges::fold_left(std::views::iota(std::size_t{0}, radius), detail::kernel_totals{},
            [layout = std::cref(layout), words = words, kind = kind, parameters = parameters, subgroup = device.subgroup_size](
                detail::kernel_totals totals, std::size_t layer) {
                return detail::with_kernel(totals, words, kind, layout.get().candidates(layer), layout.get().layer_size(layer + 1),
                    parameters, subgroup);
            });
        const std::size_t excluded = layout.special_layer() ? static_cast<std::size_t>(layout.fixed_labels()) : 0;
        const double transferred = WORD_BYTES
            * (kind == result_kind::RECORDS ? static_cast<double>(layout.entries()) * (4 * words + 3) + 3 * radius + 1 + excluded
                : (static_cast<double>(layout.entries()) + 3) * words + 2 * radius + 2 + excluded);
        const double fixed_costs = transferred / device.transfer_bytes_per_second + static_cast<double>(radius) * device.launch_seconds;
        const double lower = fixed_costs + detail::kernel_lower(kernels, device);
        const double host = static_cast<double>(preparation_steps(words, radius) + entry_words(words, kind)) * cpu.step_seconds;
        const double upper = host + device.transfer_latency_seconds * static_cast<double>(2 * radius + 2) + fixed_costs
            + detail::kernel_upper(kernels, device);
        return time_bounds{lower, upper, sequential_seconds(layout, words, kind, cpu) / lower};
    }

    // Theorem A7 for the distributed program (section M8) or its one-coordinate form (A3.4) with P
    // processes and balance c, the gather left out (it is timed apart): every process's preparation
    // (descent, layer sizes and unrank for its blocks of layers 0..delta) and its kernels and
    // transfers, from its own blocks; the upper bound is the broadcast plus the slowest process,
    // the lower bound the larger of the kernels' writes over P devices and process 0's preparation.
    [[nodiscard]] constexpr std::optional<time_bounds> distributed_bounds(const ball_layout& layout, std::size_t words, result_kind kind,
        const distribution& split, const cpu_rates& cpu, const device_rates& device, const network_rates& network)
    {
        const std::size_t radius = layout.radius();
        if (radius == 0)
            return std::nullopt;
        const std::size_t delta = split.split_layer(layout);
        // Parameters an iteration reads: h, u, l, a, v, l_* and E, or h, u, l, v, l_* and E.
        const std::size_t parameters = kind == result_kind::RECORDS ? 8 : 7;
        const std::size_t per_layer = kind == result_kind::RECORDS ? 5 : 4;
        const std::size_t new_entry = kind == result_kind::RECORDS ? 4 * words + 3 : words;
        // Process r: its preparation in word steps, and the time of its expansion.
        const auto preparation_of = [layout = std::cref(layout), split = std::cref(split), words = words, delta = delta](std::size_t rank) {
            return preparation_steps(words, layout.get().radius())
                + std::ranges::fold_left(std::views::iota(std::size_t{0}, delta + 1)
                        | std::views::transform([layout = layout, split = split, words = words, rank = rank](std::size_t layer) {
                              return static_cast<double>(split.get().initial_block(layout.get(), layer, rank).size()) * unrank_steps(words, layer);
                          }),
                    0.0, std::plus<>{});
        };
        const auto expansion_of = [layout = std::cref(layout), split = std::cref(split), words = words, kind = kind, delta = delta,
                                      parameters = parameters, per_layer = per_layer, new_entry = new_entry, device = device](std::size_t rank) {
            const index_block first = split.get().initial_block(layout.get(), delta, rank);
            struct share
            {
                index_block parents;
                detail::kernel_totals kernels;
                double transferred;
            };
            const share total = std::ranges::fold_left(std::views::iota(delta, layout.get().radius()),
                share{first, {}, static_cast<double>(first.size()) * entry_words(words, kind) + 3},
                [layout = layout, words = words, kind = kind, parameters = parameters, per_layer = per_layer, new_entry = new_entry,
                    subgroup = device.subgroup_size](share state, std::size_t layer) {
                    const index_block children = children_block(layout.get(), layer, state.parents);
                    return share{children,
                        detail::with_kernel(state.kernels, words, kind, static_cast<std::size_t>(fanout(layer)) * state.parents.size(), children.size(),
                            parameters, subgroup),
                        state.transferred + per_layer + static_cast<double>(children.size()) * new_entry};
                });
            const std::size_t layers = layout.get().radius() - delta;
            return device.transfer_latency_seconds * static_cast<double>(2 * layers + 2)
                + static_cast<double>(WORD_BYTES * total.transferred) / device.transfer_bytes_per_second
                + static_cast<double>(layers) * device.launch_seconds + detail::kernel_upper(total.kernels, device);
        };
        const double slowest = std::ranges::max(std::views::iota(std::size_t{0}, split.processes())
            | std::views::transform([cpu = cpu, preparation_of = preparation_of, expansion_of = expansion_of](std::size_t rank) {
                  return static_cast<double>(preparation_of(rank)) * cpu.step_seconds + expansion_of(rank);
              }));
        const double broadcast = network.latency_seconds + static_cast<double>(WORD_BYTES * (4 * words + 1)) / network.bytes_per_second;
        const double written = static_cast<double>(layout.entries() - layout.layer_start(delta + 1)) * written_words(words, kind);
        // At least one coordinate must be computed per unrank level. Do not substitute the
        // worst-case descent/preparation count for the *lower* preparation time of rank zero.
        const double minimum_preparation = std::ranges::fold_left(std::views::iota(std::size_t{0}, delta + 1)
            | std::views::transform([&](std::size_t layer) {
                return static_cast<double>(split.initial_block(layout, layer, 0).size()) * words * (layer + 1);
            }), 0.0, std::plus<>{}) * cpu.step_seconds;
        const double lower = std::max(written / (static_cast<double>(split.processes()) * device.steps_per_second),
            minimum_preparation);
        return time_bounds{lower, broadcast + slowest, sequential_seconds(layout, words, kind, cpu) / lower};
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_APPS_TIME_MODEL_HPP
