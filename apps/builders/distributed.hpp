#ifndef DESCARTES_APPS_DISTRIBUTED_PROGRAM_HPP
#define DESCARTES_APPS_DISTRIBUTED_PROGRAM_HPP

#include "builders/common.hpp"
#include "command_line.hpp"
#include "measurement/distributed_trace.hpp"
#include "measurement/tables.hpp"
#include "measurement/sampler.hpp"

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/distributed.hpp"
#include "descartes_orbit_ball/distributed_gather.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/mpi.hpp"
#include "descartes_orbit_ball/phases.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/verification.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <functional>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The distributed program of section M8 and its one-coordinate form (section A3.4) as a main
// function over MPI, for any device. A step that may fail on one process alone is followed by
// an agreement on the status, so that no process waits in a collective the others left.
namespace descartes_apps
{
    inline constexpr option BALANCE_OPTION{"balance", true, "c: split the ball at the first layer of at least cP records (default 2)"};
    inline constexpr option GATHER_OPTION{"gather", false,
        "collect the result on process 0 (timed apart); each layer must fit in INT_MAX elements"};

    template<int W>
    void require_gatherable(const ball::quadruple<W>& root, std::size_t radius)
    {
        // The zero orbit does not use a layer gather.
        if (root == ball::quadruple<W>{})
            return;
        const ball::ball_layout layout{radius, ball::descent(root, radius)};
        const auto layers = std::views::iota(std::size_t{0}, radius + 1);
        const auto oversized = std::ranges::find_if(layers, [&layout](std::size_t layer) {
            return layout.layer_size(layer) > ball::mpi_processes::MAX_GATHER_VALUES;
        });
        if (oversized != layers.end())
            throw std::length_error{std::format("--gather: layer {} has {} elements, exceeding the limit of {}. "
                "Omit --gather to keep the result distributed.",
                *oversized, layout.layer_size(*oversized), ball::mpi_processes::MAX_GATHER_VALUES)};
    }

    inline void report_process_error(std::string_view program, std::size_t rank, const char* error) noexcept
    {
        std::fwrite(program.data(), 1, program.size(), stderr);
        std::fprintf(stderr, " (process %zu): %s\n", rank, error);
    }

    // Runs action on this process, reporting what it throws; 0 when it returned, 2 otherwise.
    template<typename Action>
        requires std::invocable<Action&>
    [[nodiscard]] int attempt(std::string_view program, std::size_t rank, Action&& action)
    {
        try
        {
            std::invoke(action);
            return 0;
        }
        catch (const std::exception& error)
        {
            report_process_error(program, rank, error.what());
            return 2;
        }
        catch (...)
        {
            report_process_error(program, rank, "unknown error");
            return 2;
        }
    }

    // Steps 1-30 of section M8 for this process, with W-word coordinates, --warmup + --samples
    // times; Value is record<W> for the full result and fixed_integer<W> for the deltas. A sample
    // starts at a barrier and ends when this process has its blocks; its time is the slowest
    // process's, and the gather, when asked for, is timed apart (decision D12).
    template<int W, typename Value, typename MakeDevice>
    int distribute(std::string_view program, std::string_view backend, const ball::mpi_processes& world,
        const ball::input_message& message, const std::optional<ball::problem_input>& input_on_root, const command_line& options,
        MakeDevice& make_device)
    {
        constexpr bool FULL = std::same_as<Value, ball::record<W>>;
        const ball::quadruple<W> b0 = message.root<W>();
        const std::size_t radius = message.radius;
        const std::size_t rank = static_cast<std::size_t>(world.rank());
        const std::size_t processes = static_cast<std::size_t>(world.size());
        const ball::distribution split{processes, options.get_or<std::size_t>("balance", 2)};
        const result_form form = FULL ? result_form::FULL : result_form::COORDINATE;
        const std::size_t samples = options.get_or<std::size_t>("samples", 1);
        const std::size_t warmup = options.get_or<std::size_t>("warmup", 0);
        const std::optional<std::string> results = options.find<std::string>("results");
        const bool gathered = options.has("gather");
        const bool verifying = !options.has("skip-verification");
        const std::size_t entries = ball::entries_of(b0, radius);
        using device_type = std::invoke_result_t<MakeDevice&, int, const command_line&>;
        std::optional<device_type> device;
        std::optional<std::pmr::vector<Value>> local;
        // The process's device and storage, made once; this may fail on one process alone.
        if (world.maximum(attempt(program, rank, [device = std::ref(device), local = std::ref(local), make_device = std::ref(make_device),
                                                     world = std::cref(world), options = std::cref(options), b0 = b0, radius = radius,
                                                     split = split, rank = rank] {
                device.get().emplace(std::invoke(make_device.get(), world.get().local_rank(), options.get()));
                local.get().emplace(&host_memory_of(*device.get()));
                if constexpr (FULL)
                    local.get()->resize(ball::process_entries(b0, radius, split, rank));
                else
                    local.get()->reserve(ball::process_deltas(b0, radius, split, rank));
            }))
            != 0)
            return 2;
        std::pmr::vector<Value> all(rank == 0 && gathered ? (FULL ? entries : entries - 1) : 0, &host_memory_of(*device));
        std::vector<timed_sample> timed;
        std::vector<double> process_times;
        std::vector<timed_sample> arrived(rank == 0 ? processes : 0);
        if (rank == 0)
        {
            timed.reserve(samples);
            process_times.reserve(samples * processes);
        }
        std::optional<usage_sampler<decltype(usage_probe_of(*device))>> sampler;
        const char* network_setting = std::getenv("DESCARTES_NETWORK_USAGE");
        if (results)
            sampler.emplace(usage_probe_of(*device), USAGE_PERIOD, USAGE_CAPACITY,
                backend == "cuda_mpi" && network_setting && std::string_view{network_setting} == "1");
        std::optional<ball::verdict> answer;
        // The measurement loop: every round is collective, and it stops at the first failure.
        for (std::size_t round = 0; round != warmup + samples; ++round)
        {
            ball::phase_times phases;
            if constexpr (!FULL)
                local->clear();
            // W is already agreed outside the timer. M8's timed input is exactly (b0,d),
            // not the MAX_WORDS-sized setup envelope. Use what the broadcast actually returns.
            std::array<ball::word, 4 * W + 1> payload{};
            if (rank == 0)
            {
                std::ranges::copy_n(message.coordinates.begin(), 4 * W, payload.begin());
                payload.back() = radius;
            }
            world.barrier();
            const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            phases.measure(ball::phase::NETWORK, [world = std::cref(world), payload = std::span{payload}] {
                world.get().broadcast(std::span<ball::word>{payload}, 0);
            });
            ball::quadruple<W> received;
            std::ranges::copy_n(payload.begin(), 4 * W, (received | std::views::transform(&ball::fixed_integer<W>::words) | std::views::join).begin());
            const int built = attempt(program, rank, [device = std::ref(device), local = std::ref(local), phases = std::ref(phases),
                                                         b0 = received, radius = static_cast<std::size_t>(payload.back()), split = split, rank = rank] {
                ball::timed_device timed_on{*device.get(), phases.get()};
                if constexpr (FULL)
                    ball::build_process_ball(timed_on, b0, radius, split, rank, *local.get());
                else
                    ball::build_process_deltas(timed_on, b0, radius, split, rank, std::back_inserter(*local.get()));
            });
            const timed_sample mine = sample_of(std::chrono::steady_clock::now() - start, phases);
            if (world.maximum(built) != 0)
                return 2;
            world.gather(std::span{&mine, 1}, std::span{arrived}, 0);
            double gather_seconds = std::numeric_limits<double>::quiet_NaN();
            if (gathered)
            {
                // Steps 26-30: process 0 receives the result in record order.
                world.barrier();
                const std::chrono::steady_clock::time_point gather_start = std::chrono::steady_clock::now();
                if constexpr (FULL)
                    ball::gather_ball<W>(world, b0, radius, split, *local, all);
                else
                    ball::gather_deltas<W>(world, b0, radius, split, *local, all);
                gather_seconds = seconds_of(std::chrono::steady_clock::now() - gather_start);
            }
            if (rank == 0)
            {
                if (round >= warmup)
                {
                    timed_sample slowest = *std::ranges::max_element(arrived, {}, &timed_sample::seconds);
                    slowest.gather_seconds = gather_seconds;
                    timed.push_back(slowest);
                    std::ranges::copy(arrived | std::views::transform(&timed_sample::seconds), std::back_inserter(process_times));
                    std::println("sample={} seconds={:.9f}", round - warmup, slowest.seconds);
                }
                if (gathered && verifying && answer != ball::verdict::REJECTED)
                    answer = verified(b0, radius, all);
            }
        }
        int status = 0;
        if (const std::optional<std::string> records_path = options.find<std::string>("records"))
        {
            status = attempt(program, rank, [all = std::span<const Value>{all}, local = std::span<const Value>{*local},
                                                records_path = std::cref(*records_path), split = split, rank = rank, radius = radius,
                                                form = form, gathered = gathered] {
                if (!gathered)
                    ball::write_result(ball::process_file(records_path.get(), rank),
                        header_of(W, form, radius, split.processes(), split.balance(), rank), local);
                else if (rank == 0)
                    ball::write_result(records_path.get(), header_of(W, form, radius), all);
            });
        }
        if (results)
        {
            const distributed_trace trace = distributed_trace::gather(world, sampler->finish());
            if (rank == 0)
                status = std::max(status, attempt(program, rank, [results = std::cref(*results), options = std::cref(options),
                                                                     timed = std::span<const timed_sample>{timed},
                                                                     process_times = std::span<const double>{process_times},
                                                                     trace = std::cref(trace), processes = processes,
                                                                     input = std::cref(*input_on_root), backend = backend, entries = entries,
                                                                     b0 = b0, radius = radius] {
                    const run_identity run = identity_of(options.get(), backend, processes);
                    std::filesystem::create_directories(results.get());
                    write_samples(results.get(), run, facts_of(input.get(), entries, candidates_of(b0, radius)), timed, true, true);
                    write_process_times(results.get(), run, process_times);
                    write_usage(results.get(), run, trace.get().by_rank());
                }));
        }
        if (rank == 0)
            std::println("result={} entries={} words={} processes={} samples={} gathered={} verification={}", name_of(form), entries, W,
                processes, samples, gathered ? "yes" : "no", answer ? name_of(*answer) : "skipped");
        if (answer == ball::verdict::REJECTED)
            status = std::max(status, 1);
        return world.maximum(status);
    }

    // The main function of a distributed builder: make_device(local rank, options) gives the
    // process's device.
    template<typename MakeDevice>
    int run_distributed(std::string_view program, std::string_view backend, int& argc, char**& argv, std::span<const option> known,
        MakeDevice make_device)
    {
        const ball::mpi_session session{argc, argv};
        const ball::mpi_processes world{MPI_COMM_WORLD};
        const std::size_t rank = static_cast<std::size_t>(world.rank());
        std::optional<command_line> parsed;
        // Every process reads the same arguments, so they fail together; the values used after
        // the broadcast are checked here, before any process has to wait for another.
        if (world.maximum(attempt(program, rank, [parsed = std::ref(parsed), argc = argc, argv = argv, known = known, world_size = world.size()] {
                parsed.get().emplace(std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, known);
                (void)result_form_of(*parsed.get());
                if (parsed.get()->get_or<std::size_t>("samples", 1) == 0)
                    throw std::invalid_argument{"--samples must be positive"};
                const auto samples = parsed.get()->get_or<std::size_t>("samples", 1);
                const auto warmup = parsed.get()->get_or<std::size_t>("warmup", 0);
                if (warmup > std::numeric_limits<std::size_t>::max() - samples
                    || samples > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(world_size))
                    throw std::length_error{"too many benchmark rounds"};
                (void)ball::distribution{1, parsed.get()->get_or<std::size_t>("balance", 2)};
            })) != 0)
            return 2;
        try
        {
            const command_line& options = *parsed;
            if (options.has("help"))
            {
                if (rank == 0)
                    std::print("{}", usage(program, known));
                return 0;
            }
            // Step 1: process 0 reads the input and sends it; W = 0 tells the others it could not.
            std::optional<ball::input_message> on_root;
            std::optional<ball::problem_input> input;
            if (rank == 0)
            {
                on_root = ball::input_message{};
                (void)attempt(program, rank, [on_root = std::ref(on_root), input = std::ref(input), options = std::cref(options)] {
                    input.get() = load_input(options.get().get<std::string>("input"));
                    on_root.get() = ball::with_width(input.get()->words(),
                        [input = std::cref(*input.get()), gathered = options.get().has("gather")]<int W>() {
                            const ball::quadruple<W> root = *ball::encoded<W>(input.get().root);
                            const std::size_t radius = input.get().radius;
                            if (gathered)
                                require_gatherable(root, radius);
                            return ball::input_message::of(root, radius);
                        });
                });
            }
            const ball::input_message message = ball::broadcast_input(world, on_root);
            if (message.words == 0)
                return 2;
            const result_form form = result_form_of(options);
            return ball::with_width(static_cast<int>(message.words), [program = program, backend = backend, world = std::cref(world),
                                                                         message = std::cref(message), input = std::cref(input), options = std::cref(options),
                                                                         make_device = std::ref(make_device), form = form]<int W>() {
                return form == result_form::FULL
                    ? distribute<W, ball::record<W>>(program, backend, world.get(), message.get(), input.get(), options.get(), make_device.get())
                    : distribute<W, ball::fixed_integer<W>>(program, backend, world.get(), message.get(), input.get(), options.get(),
                          make_device.get());
            });
        }
        catch (const std::exception& error)
        {
            report_process_error(program, rank, error.what());
            world.abort(2);
        }
        catch (...)
        {
            report_process_error(program, rank, "unknown error");
            world.abort(2);
        }
    }
} // namespace descartes_apps

#endif // DESCARTES_APPS_DISTRIBUTED_PROGRAM_HPP
