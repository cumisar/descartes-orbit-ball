// descartes_cuda_mpi: the distributed program (section M8) with one CUDA device per process.
#include "builders/distributed.hpp"

#include "descartes_orbit_ball/cuda_device.hpp"

#include <array>

namespace
{
    constexpr std::array<descartes_apps::option, 14> OPTIONS{{descartes_apps::INPUT_OPTION, descartes_apps::RESULT_OPTION,
        descartes_apps::RECORDS_OPTION, descartes_apps::SKIP_OPTION, descartes_apps::BALANCE_OPTION, descartes_apps::GATHER_OPTION,
        descartes_apps::CASE_OPTION, descartes_apps::STUDY_OPTION, descartes_apps::BLOCK_OPTION,
        descartes_apps::SAMPLES_OPTION, descartes_apps::WARMUP_OPTION, descartes_apps::RESULTS_OPTION, 
        {"device", true, "the CUDA device ordinal (default: the process's rank on its node)"}, descartes_apps::HELP_OPTION}};
} // namespace

int main(int argc, char** argv)
{
    return descartes_apps::run_distributed("descartes_cuda_mpi", "cuda_mpi", argc, argv, OPTIONS,
        [](int local_rank, const descartes_apps::command_line& options) {
            return descartes_orbit_ball::cuda_device{options.get_or<int>("device", local_rank)};
        });
}
