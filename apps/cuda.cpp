// descartes_cuda: the program for a GPU (section M7) on one CUDA device.
#include "builders/single_node.hpp"

#include "descartes_orbit_ball/cuda_device.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace
{
    constexpr std::array<descartes_apps::option, 12> OPTIONS{{descartes_apps::INPUT_OPTION, descartes_apps::RESULT_OPTION,
        descartes_apps::RECORDS_OPTION, descartes_apps::SKIP_OPTION, descartes_apps::CASE_OPTION, descartes_apps::STUDY_OPTION, descartes_apps::BLOCK_OPTION,
        descartes_apps::SAMPLES_OPTION, descartes_apps::WARMUP_OPTION, descartes_apps::RESULTS_OPTION, 
        {"device", true, "the CUDA device ordinal (default 0)"}, descartes_apps::HELP_OPTION}};
} // namespace

int main(int argc, char** argv)
{
    return descartes_apps::run_single_node("descartes_cuda", std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)},
        OPTIONS, [](const descartes_apps::command_line& options) {
            return descartes_apps::device_builder<descartes_orbit_ball::cuda_device>{
                descartes_orbit_ball::cuda_device{options.get_or<int>("device", 0)}, "cuda"};
        });
}
