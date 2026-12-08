#include "benchmark/collection.hpp"
#include "benchmark/sizing.hpp"
#include "command_line.hpp"

#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
    using descartes_apps::benchmark_plan;
    using descartes_apps::command_line;
    using descartes_apps::option;

    constexpr std::array<option, 7> OPTIONS{{
        {"plan", true, "the plan file"},
        {"results", true, "the directory for the tables, the logs and manifest.json"},
        {"size", false, "select an input and sample count; write selected-plan.txt without changing the source plan"},
        {"pilot-plan", true, "optional one-node plan for sizing a server collection"},
        {"memory-mib", true, "sizing output-memory budget, or auto (default auto)"},
        {"seconds", true, "sizing target per configuration launch, including verification (default 90)"},
        {"help", false, "print this text"},
    }};

}

int main(int argc, char** argv)
{
    try
    {
        const command_line options{std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, OPTIONS};
        if (options.has("help"))
        {
            std::print("{}", descartes_apps::usage("descartes_benchmark", OPTIONS));
            return 0;
        }
        const std::filesystem::path plan_file = std::filesystem::absolute(options.get<std::string>("plan"));
        const std::filesystem::path results = std::filesystem::absolute(options.get<std::string>("results"));
        benchmark_plan plan = descartes_apps::load_plan(plan_file);
        if (options.has("size"))
        {
            std::filesystem::path generator{argv[0]};
            generator.replace_filename("descartes_generate");
            const descartes_apps::sizing_target target{std::filesystem::absolute(options.get_or<std::string>("pilot-plan", plan_file.string())),
                options.get_or<std::string>("memory-mib", "auto"), options.get_or<double>("seconds", 90)};
            descartes_apps::size_input(target, std::move(plan), results, generator);
            return 0;
        }
        if (options.has("pilot-plan") || options.has("memory-mib") || options.has("seconds"))
            throw std::invalid_argument{"--pilot-plan, --memory-mib and --seconds require --size"};
        return descartes_apps::succeeded(descartes_apps::collect(plan, plan_file, results)) ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::println(stderr, "descartes_benchmark: {}", error.what());
        return 2;
    }
}
