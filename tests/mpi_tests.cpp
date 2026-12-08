#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "builders/distributed.hpp"

#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/distributed.hpp"
#include "descartes_orbit_ball/distributed_gather.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/mpi.hpp"
#include "descartes_orbit_ball/reference_device.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "sequential_results.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

// Run under mpiexec with any number of processes: every process runs every case.
namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::input;
    using descartes_test::registration;

    [[nodiscard]] ball::mpi_processes world()
    {
        return ball::mpi_processes{MPI_COMM_WORLD};
    }

    constexpr std::array<std::size_t, 3> BALANCES{1, 2, 5};

    const registration result_gather_limit{"gather admission checks layer counts without allocating a result", [](checks& check) {
        const auto regular = *ball::encoded<1>(descartes_test::exact(-3, 5, 8, 8));
        const auto two_fixed_labels = *ball::encoded<1>(descartes_test::exact(0, 0, 1, 1));
        // The entire regular ball at d=19 exceeds INT_MAX, but each layer still fits.
        descartes_apps::require_gatherable(regular, 19);
        descartes_apps::require_gatherable(two_fixed_labels, 19);
        descartes_apps::require_gatherable(ball::quadruple<1>{}, ball::MAX_RADIUS + 1);
        check.throws<std::length_error>([regular] { descartes_apps::require_gatherable(regular, 20); });
        check.throws<std::length_error>([two_fixed_labels] { descartes_apps::require_gatherable(two_fixed_labels, 20); });
    }};

    const registration broadcast_carries_the_input{"the broadcast gives every process (b0, d)", [](checks& check) {
        const ball::quadruple<2> b0 = *ball::encoded<2>(ball::scaled(descartes_test::exact(-3, 5, 8, 8), ball::big_integer{1} << 70));
        const ball::input_message message = ball::broadcast_input(world(),
            world().rank() == 0 ? std::optional{ball::input_message::of(b0, 6)} : std::nullopt);
        check.equal(message.words, ball::word{2});
        check.equal(message.radius, ball::word{6});
        check.expect(message.root<2>() == b0, "b0");
    }};

    const registration processes_hold_their_blocks{"each process holds the sequential records of its blocks (theorem M5)",
        [](checks& check) {
            const std::size_t processes = static_cast<std::size_t>(world().size());
            const std::size_t rank = static_cast<std::size_t>(world().rank());
            std::ranges::for_each(descartes_compat::cartesian_product(descartes_test::with_zero_orbit(), BALANCES),
                [check = std::ref(check), processes = processes, rank = rank](std::tuple<const input&, const std::size_t&> parameters) {
                    const auto& [entry, balance] = parameters;
                    ball::with_width(ball::required_words(entry.b0, entry.radius),
                        [check = check, processes = processes, rank = rank, entry = std::cref(entry), balance = balance]<int W>() {
                            const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                            const std::size_t radius = entry.get().radius;
                            const ball::distribution split{processes, balance};
                            ball::reference_device device;
                            std::vector<ball::record<W>> local(ball::process_entries(b0, radius, split, rank));
                            const std::random_access_iterator auto last = ball::build_process_ball(device, b0, radius, split, rank, local);
                            check.get().expect(last == local.end(), entry.get().name + ": every slot written");
                            // Process 0 gathers; the layers in rank order make (N_i).
                            const std::vector<ball::record<W>> expected = descartes_test::sequential_records(b0, radius);
                            std::vector<ball::record<W>> all(rank == 0 ? expected.size() : 0);
                            ball::gather_ball<W>(world(), b0, radius, split, local, all);
                            if (rank == 0)
                                check.get().expect(all == expected, entry.get().name + ": gathered (N_i)");
                        });
                });
        }};

    const registration processes_hold_their_deltas{"each process gives the deltas of its blocks (section A3.4)", [](checks& check) {
        const std::size_t processes = static_cast<std::size_t>(world().size());
        const std::size_t rank = static_cast<std::size_t>(world().rank());
        std::ranges::for_each(descartes_compat::cartesian_product(descartes_test::with_zero_orbit(), BALANCES),
            [check = std::ref(check), processes = processes, rank = rank](std::tuple<const input&, const std::size_t&> parameters) {
                const auto& [entry, balance] = parameters;
                ball::with_width(ball::required_words(entry.b0, entry.radius),
                    [check = check, processes = processes, rank = rank, entry = std::cref(entry), balance = balance]<int W>() {
                        const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                        const std::size_t radius = entry.get().radius;
                        const ball::distribution split{processes, balance};
                        ball::reference_device device;
                        std::vector<ball::fixed_integer<W>> local;
                        ball::build_process_deltas(device, b0, radius, split, rank, std::back_inserter(local));
                        check.get().equal(local.size(), ball::process_deltas(b0, radius, split, rank));
                        const std::vector<ball::fixed_integer<W>> expected = descartes_test::sequential_deltas(b0, radius);
                        std::vector<ball::fixed_integer<W>> all(rank == 0 ? expected.size() : 0);
                        ball::gather_deltas<W>(world(), b0, radius, split, local, all);
                        if (rank == 0)
                            check.get().expect(all == expected, entry.get().name + ": gathered delta_i");
                    });
            });
    }};
} // namespace

int main(int argc, char** argv)
{
    const ball::mpi_session session{argc, argv};
    const int status = descartes_test::run(std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)});
    return world().maximum(status);
}
