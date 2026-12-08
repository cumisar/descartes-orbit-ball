#include "descartes_orbit_ball/cuda_device.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/width.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "sequential_results.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory_resource>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

// The device programs on a GPU (device 0): they need one, so CTest labels them gpu.
namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::input;
    using descartes_test::registration;

    const registration gpu_gives_the_records{"the GPU program gives (N_i) into pinned memory (theorem M4)", [](checks& check) {
        ball::cuda_device device{0};
        std::ranges::for_each(descartes_test::with_zero_orbit(), [check = std::ref(check), device = std::ref(device)](const input& entry) {
            ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, device = device, entry = std::cref(entry)]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                std::pmr::vector<ball::record<W>> records(ball::entries_of(b0, entry.get().radius), &device.get().host_memory());
                ball::build_ball_on(device.get(), b0, entry.get().radius, records);
                check.get().expect(std::ranges::equal(records, descartes_test::sequential_records(b0, entry.get().radius)),
                    entry.get().name + ": (N_i)");
            });
        });
    }};

    const registration gpu_gives_the_deltas{"the one-coordinate GPU program gives delta_i (section A3.3)", [](checks& check) {
        ball::cuda_device device{0};
        std::ranges::for_each(descartes_test::with_zero_orbit(), [check = std::ref(check), device = std::ref(device)](const input& entry) {
            ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, device = device, entry = std::cref(entry)]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                std::vector<ball::fixed_integer<W>> deltas;
                ball::build_coordinate_ball_on(device.get(), b0, entry.get().radius, std::back_inserter(deltas));
                check.get().expect(deltas == descartes_test::sequential_deltas(b0, entry.get().radius), entry.get().name + ": delta_i");
            });
        });
    }};

    const registration gpu_reports_its_device{"the device describes itself", [](checks& check) {
        const descartes_device_information information = ball::cuda_device{0}.describe();
        check.expect(information.major >= 3, "compute capability 3.x or later");
        check.expect(information.total_memory > 0, "device memory");
    }};

    const registration gpu_advances_an_empty_layer{"an empty device expansion advances the coordinate layer", [](checks& check) {
        ball::cuda_device device{0};
        auto layers = device.make_coordinate_layers<1>(0, {});
        layers.load(0, {});
        layers.expand(ball::layer_step{});
        layers.store(1, {});
        check.throws<std::runtime_error>([layers = std::ref(layers)] { layers.get().store(0, {}); });
    }};
} // namespace
