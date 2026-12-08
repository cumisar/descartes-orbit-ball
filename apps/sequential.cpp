// descartes_sequential: the sequential program without the key set (section M5), not vectorized.
#if defined(_OPENMP) || defined(_GLIBCXX_PARALLEL)
#error "the sequential program must not use a parallel runtime"
#endif

#include "builders/single_node.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace
{
    constexpr std::array<descartes_apps::option, 11> OPTIONS{{descartes_apps::INPUT_OPTION, descartes_apps::RESULT_OPTION,
        descartes_apps::RECORDS_OPTION, descartes_apps::SKIP_OPTION, descartes_apps::CASE_OPTION, descartes_apps::STUDY_OPTION, descartes_apps::BLOCK_OPTION,
        descartes_apps::SAMPLES_OPTION, descartes_apps::WARMUP_OPTION, descartes_apps::RESULTS_OPTION, descartes_apps::HELP_OPTION}};
} // namespace

int main(int argc, char** argv)
{
    return descartes_apps::run_single_node("descartes_sequential", std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)},
        OPTIONS, [](const descartes_apps::command_line&) { return descartes_apps::sequential_builder{}; });
}
