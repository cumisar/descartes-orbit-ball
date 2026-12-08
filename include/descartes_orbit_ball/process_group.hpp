#ifndef DESCARTES_ORBIT_BALL_PROCESS_GROUP_HPP
#define DESCARTES_ORBIT_BALL_PROCESS_GROUP_HPP

#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <concepts>
#include <span>
#include <type_traits>

// What the distributed program asks of its processes (section M8): their number and its own,
// the broadcast of step 1 and the gather of step 28. A message is any trivially copyable value.
namespace descartes_orbit_ball
{
    template<typename Value>
    concept message = std::is_trivially_copyable_v<Value>;

    template<typename Group>
    concept process_group = requires(const Group& group, std::span<record<1>> values, std::span<const record<1>> mine) {
        { group.rank() } -> std::same_as<int>;
        { group.size() } -> std::same_as<int>;
        group.broadcast(values, 0);
        group.gather(mine, values, 0);
    };

    // One process and no message passing: P = 1.
    class single_process
    {
    public:
        [[nodiscard]] constexpr int rank() const noexcept { return 0; }

        [[nodiscard]] constexpr int size() const noexcept { return 1; }

        template<message Value>
        constexpr void broadcast(std::span<Value>, int) const noexcept
        {
        }

        template<message Value>
        constexpr void gather(std::span<const Value> mine, std::span<Value> all, int) const
        {
            std::ranges::copy(mine, all.begin());
        }
    };

    static_assert(process_group<single_process>);
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_PROCESS_GROUP_HPP
