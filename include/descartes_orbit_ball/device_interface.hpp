#ifndef DESCARTES_ORBIT_BALL_DEVICE_INTERFACE_HPP
#define DESCARTES_ORBIT_BALL_DEVICE_INTERFACE_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"

#include <descartes_device/device.h>

#include <algorithm>

// The host types in the plain structs of the C interface of the CUDA library.
namespace descartes_orbit_ball
{
    // (l_*, E) as the kernel reads them (step 9 of section M7).
    [[nodiscard]] constexpr descartes_special special_constants(const descent_result& special) noexcept
    {
        descartes_special constants{special.layer.has_value() ? 1u : 0u, special.layer.value_or(0),
            special.excluded.numbers().size(), {0, 0}};
        std::ranges::copy(special.excluded.numbers(), constants.numbers);
        return constants;
    }

    [[nodiscard]] constexpr descartes_layer_step launch_of(const layer_step& step) noexcept
    {
        return {step.layer, step.layer_start, step.fanout, step.parent_offset, step.child_offset, step.first_candidate,
            step.candidates};
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_DEVICE_INTERFACE_HPP
