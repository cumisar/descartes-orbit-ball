// Independent microbenchmarks of the rates in A1.
#include "../include/descartes_orbit_ball/macos_compat.hpp"
#include "analysis/calibration.hpp"
#include "command_line.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"

#ifdef DESCARTES_CALIBRATE_CUDA
#include "descartes_device/device.h"
#endif
#ifdef DESCARTES_CALIBRATE_MPI
#include <mpi.h>
#endif

#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <print>
#include <span>
#include <unistd.h>

namespace
{
    namespace ball = descartes_orbit_ball;
    using clock_type = std::chrono::steady_clock;
    constexpr std::array<descartes_apps::option, 6> OPTIONS{{
        {"output", true, "the calibration CSV file"},
        {"seconds", true, "minimum CPU sample duration (default 0.1)"},
        {"samples", true, "calibration repetitions (default 5)"},
        {"cpu-only", false, "do not initialize MPI or CUDA"},
        {"device", true, "CUDA ordinal (default: node-local MPI rank)"},
        {"help", false, "print this text"},
    }};

    // An opaque compiler barrier retains each round of real carry-chain arithmetic. Unsigned
    // wraparound is intentional. This measures a proxy word step, not an orbit construction.
    double cpu_sample(double seconds)
    {
        ball::fixed_integer<8> value = ball::fixed_integer<8>::of(-11);
        const ball::fixed_integer<8> increment = ball::fixed_integer<8>::of(713);
        std::size_t rounds = 0;
        const auto start = clock_type::now();
        double elapsed = 0;
        do
        {
            for (int i = 0; i < 4096; ++i)
            {
                value += increment;
                asm volatile("" : "+m"(value) : : "memory");
            }
            rounds += 4096;
            elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
        } while (elapsed < seconds);
        return elapsed / (8.0 * static_cast<double>(rounds));
    }

    struct measurement
    {
        std::size_t ranks;
        std::string metric;
        double value;
        std::string unit;
    };

#ifdef DESCARTES_CALIBRATE_MPI
    void mpi_check(int error)
    {
        if (error != MPI_SUCCESS)
            throw std::runtime_error{"MPI calibration call failed"};
    }

    // The slowest rank's median collective time. The barrier is outside the timed batch.
    double broadcast_sample(MPI_Comm group, std::span<char> bytes, std::size_t samples)
    {
        constexpr int REPEATS = 32;
        std::vector<double> times(samples);
        std::ranges::generate(times, [group = group, bytes = bytes] {
            mpi_check(MPI_Barrier(group));
            const double start = MPI_Wtime();
            for (int k = 0; k < REPEATS; ++k)
                mpi_check(MPI_Bcast(bytes.data(), static_cast<int>(bytes.size()), MPI_BYTE, 0, group));
            double local = (MPI_Wtime() - start) / REPEATS;
            double slowest = 0;
            mpi_check(MPI_Allreduce(&local, &slowest, 1, MPI_DOUBLE, MPI_MAX, group));
            return slowest;
        });
        return descartes_apps::median(std::move(times));
    }
#endif

    int calibrate(const descartes_apps::command_line& options, int rank, int processes)
    {
        const double seconds = descartes_apps::positive_number(options.get_or<std::string>("seconds", "0.1"));
        const std::size_t samples = options.get_or<std::size_t>("samples", 5);
        if (samples == 0)
            throw std::invalid_argument{"--samples must be positive"};
        std::vector<double> cpu(samples);
        std::ranges::generate(cpu, std::bind_front(cpu_sample, seconds));
        std::vector<measurement> rates{{0, "cpu_step_seconds", descartes_apps::median(std::move(cpu)), "seconds/word-step"}};
#ifdef DESCARTES_CALIBRATE_CUDA
        if (!options.has("cpu-only"))
        {
            int local_rank = 0;
#ifdef DESCARTES_CALIBRATE_MPI
            MPI_Comm local = MPI_COMM_NULL;
            mpi_check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local));
            mpi_check(MPI_Comm_rank(local, &local_rank));
            mpi_check(MPI_Comm_free(&local));
#endif
            descartes_context* raw = nullptr;
            auto status = descartes_context_create(options.get_or<int>("device", local_rank), &raw);
            if (status.code)
                throw std::runtime_error{status.message};
            const std::unique_ptr<descartes_context, decltype(&descartes_context_destroy)> context{raw, descartes_context_destroy};
            descartes_calibration result{};
            status = descartes_calibrate_device(context.get(), samples, &result);
            if (status.code)
                throw std::runtime_error{status.message};
            rates.insert(rates.end(), {{0, "device_steps_per_second", result.steps_per_second, "word-steps/second"},
                {0, "chain_steps_per_second", result.chain_steps_per_second, "word-steps/second"},
                {0, "memory_bytes_per_second", result.memory_bytes_per_second, "bytes/second"},
                {0, "launch_seconds", result.launch_seconds, "seconds"},
                {0, "transfer_latency_seconds", result.transfer_latency_seconds, "seconds"},
                {0, "transfer_bytes_per_second", result.transfer_bytes_per_second, "bytes/second"},
                {0, "subgroup_size", static_cast<double>(result.subgroup_size), "threads"}});
        }
#endif
#ifdef DESCARTES_CALIBRATE_MPI
        if (!options.has("cpu-only"))
        {
            // Use the slowest processor/device for the allocation's common rates. Each network
            // rate is measured at the actual P; no interpolation to unmeasured process counts.
            for (auto& rate : rates)
            {
                double reduced = 0;
                const bool time = rate.unit.starts_with("seconds");
                mpi_check(MPI_Allreduce(&rate.value, &reduced, 1, MPI_DOUBLE, time ? MPI_MAX : MPI_MIN, MPI_COMM_WORLD));
                rate.value = reduced;
            }
            for (int p = 1; p <= processes; ++p)
            {
                MPI_Comm group = MPI_COMM_NULL;
                mpi_check(MPI_Comm_split(MPI_COMM_WORLD, rank < p ? 0 : MPI_UNDEFINED, rank, &group));
                if (rank < p)
                {
                    std::vector<char> data(4 * 1024 * 1024);
                    const double latency = broadcast_sample(group, std::span{data}.first(1), samples);
                    const double large = broadcast_sample(group, data, samples);
                    rates.push_back({static_cast<std::size_t>(p), "network_latency_seconds", latency, "seconds"});
                    // P=1 has no link; do not fabricate its bandwidth from timer noise.
                    if (p > 1 && large > latency)
                    {
                        rates.push_back({static_cast<std::size_t>(p), "network_bytes_per_second", data.size() / (large - latency), "bytes/second"});
                    }
                    mpi_check(MPI_Comm_free(&group));
                }
                mpi_check(MPI_Barrier(MPI_COMM_WORLD));
            }
        }
#endif
        if (rank == 0)
        {
            const std::filesystem::path output = options.get<std::string>("output");
            if (output.has_parent_path())
                std::filesystem::create_directories(output.parent_path());
            std::ofstream out{output};
            if (!out)
                throw std::runtime_error{"cannot write calibration file"};
            descartes_compat::println(out, "ranks,metric,value,unit");
            std::ranges::for_each(rates, [out = std::ref(out)](const measurement& rate) {
                descartes_compat::println(out.get(), "{},{},{:.17g},{}", rate.ranks, rate.metric, rate.value, rate.unit);
            });
            out.close();
            if (!out)
                throw std::runtime_error{"calibration file write failed"};
            std::ofstream metadata{output.string() + ".txt"};
            std::array<char, 256> hostname{};
            gethostname(hostname.data(), hostname.size() - 1);
            descartes_compat::println(metadata, "host={}\nprocesses={}\ncpu_protocol=8-word carry addition; opaque barrier per addition\nsamples={}\nminimum_cpu_sample_seconds={}\ncompiler={}\ncpu_only={}",
                hostname.data(), processes, samples, seconds, __VERSION__, options.has("cpu-only"));
            std::println("calibration={} rates={}", output.string(), rates.size());
        }
        return 0;
    }
} // namespace

int main(int argc, char** argv)
{
    bool initialized = false;
    int rank = 0, processes = 1;
    try
    {
        const descartes_apps::command_line options{std::span<char* const>{argv + 1, static_cast<std::size_t>(argc - 1)}, OPTIONS};
        if (options.has("help"))
        {
            std::print("{}", descartes_apps::usage("descartes_calibrate", OPTIONS));
            return 0;
        }
#ifdef DESCARTES_CALIBRATE_MPI
        if (!options.has("cpu-only"))
        {
            mpi_check(MPI_Init(&argc, &argv));
            initialized = true;
            mpi_check(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
            mpi_check(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
            mpi_check(MPI_Comm_size(MPI_COMM_WORLD, &processes));
        }
#endif
        const int status = calibrate(options, rank, processes);
#ifdef DESCARTES_CALIBRATE_MPI
        if (initialized)
            MPI_Finalize();
#endif
        return status;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "descartes_calibrate (rank %d): %s\n", rank, error.what());
#ifdef DESCARTES_CALIBRATE_MPI
        if (initialized)
            MPI_Abort(MPI_COMM_WORLD, 2);
#endif
        return 2;
    }
}
