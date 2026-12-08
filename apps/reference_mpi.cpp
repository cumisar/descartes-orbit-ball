// descartes_reference_mpi: the distributed program (section M8) on the host reference device,
// to test the distributed program where there is no GPU. It measures nothing about a GPU.
#include "builders/distributed.hpp"

#include "descartes_orbit_ball/reference_device.hpp"

#include <array>

namespace
{
    constexpr std::array<descartes_apps::option, 13> OPTIONS{{descartes_apps::INPUT_OPTION, descartes_apps::RESULT_OPTION,
        descartes_apps::RECORDS_OPTION, descartes_apps::SKIP_OPTION, descartes_apps::BALANCE_OPTION, descartes_apps::GATHER_OPTION,
        descartes_apps::CASE_OPTION, descartes_apps::STUDY_OPTION, descartes_apps::BLOCK_OPTION,
        descartes_apps::SAMPLES_OPTION, descartes_apps::WARMUP_OPTION, descartes_apps::RESULTS_OPTION, descartes_apps::HELP_OPTION}};
} // namespace

int main(int argc, char** argv)
{
    return descartes_apps::run_distributed("descartes_reference_mpi", "reference_mpi", argc, argv, OPTIONS,
        [](int, const descartes_apps::command_line&) { return descartes_orbit_ball::reference_device{}; });
}
