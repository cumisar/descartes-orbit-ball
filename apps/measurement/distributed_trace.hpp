#ifndef DESCARTES_APPS_DISTRIBUTED_TRACE_HPP
#define DESCARTES_APPS_DISTRIBUTED_TRACE_HPP

#include "measurement/sampler.hpp"
#include "descartes_orbit_ball/mpi.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace descartes_apps
{
    class distributed_trace
    {
        std::vector<std::size_t> lengths_;
        std::vector<usage_sample> points_;

    public:
        // Rank zero owns the gathered trace. All ranks participate in both gathers.
        [[nodiscard]] static distributed_trace gather(const descartes_orbit_ball::mpi_processes& world,
            std::span<const usage_sample> local)
        {
            const std::array<std::size_t, 1> length{local.size()};
            distributed_trace trace;
            if (world.rank() == 0)
                trace.lengths_.resize(static_cast<std::size_t>(world.size()));
            world.gather(std::span<const std::size_t>{length}, std::span{trace.lengths_}, 0);
            trace.points_.resize(std::ranges::fold_left(trace.lengths_, std::size_t{0}, std::plus<>{}));
            world.gather(local, std::span{trace.points_}, 0);
            return trace;
        }

        [[nodiscard]] std::vector<std::span<const usage_sample>> by_rank() const &
        {
            std::vector<std::span<const usage_sample>> result;
            result.reserve(lengths_.size());
            std::ranges::fold_left(lengths_, std::size_t{0},
                [result = std::ref(result), points = std::span<const usage_sample>{points_}](std::size_t offset, std::size_t length) {
                    result.get().push_back(points.subspan(offset, length));
                    return offset + length;
                });
            return result;
        }

        std::vector<std::span<const usage_sample>> by_rank() const && = delete;

    private:
        distributed_trace() = default;
    };
}

#endif
