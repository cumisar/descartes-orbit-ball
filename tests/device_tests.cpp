#include "descartes_orbit_ball/cuda_device.hpp"
#include "descartes_orbit_ball/device_interface.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/reference_device.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <descartes_device/kernel.hpp>

#include "harness.hpp"
#include "inputs.hpp"
#include "sequential_results.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

namespace
{
    namespace ball = descartes_orbit_ball;
    namespace device = descartes_device;
    using descartes_test::checks;
    using descartes_test::input;
    using descartes_test::registration;

    // A device made of the CUDA library's kernel iteration (kernel.hpp, C++17) compiled for the
    // host: the code the library launches, run over host memory. Host and device records have
    // one layout (section A1); bit_cast moves between the two types.
    template<int W>
    class kernel_copy_record_layers
    {
    private:
        std::array<std::vector<device::record<W>>, 2> layers_;
        descartes_special special_;

    public:
        kernel_copy_record_layers(std::size_t capacity, const ball::descent_result& special)
            : layers_{std::vector<device::record<W>>(capacity), std::vector<device::record<W>>(capacity)},
              special_{ball::special_constants(special)}
        {
        }

        void load(std::size_t layer, std::span<const ball::record<W>> from)
        {
            std::ranges::transform(from, layers_[layer % 2].begin(), [](const ball::record<W>& value) { return std::bit_cast<device::record<W>>(value); });
        }

        void expand(const ball::layer_step& step)
        {
            const descartes_layer_step launch = ball::launch_of(step);
            std::ranges::for_each(std::views::iota(step.first_candidate, step.first_candidate + step.candidates),
                [launch = launch, special = special_, parents = layers_[step.layer % 2].data(),
                    children = layers_[(step.layer + 1) % 2].data()](std::size_t g) {
                    device::expand<W>(launch, special, parents, children, nullptr, g);
                });
        }

        void store(std::size_t layer, std::span<ball::record<W>> to) const
        {
            std::ranges::transform(layers_[layer % 2] | std::views::take(to.size()), to.begin(),
                [](const device::record<W>& value) { return std::bit_cast<ball::record<W>>(value); });
        }
    };

    template<int W>
    class kernel_copy_coordinate_layers
    {
    private:
        std::array<std::vector<device::labelled<W>>, 2> layers_;
        std::vector<device::coordinate<W>> deltas_;
        std::size_t newest_ = 0;
        descartes_special special_;

    public:
        kernel_copy_coordinate_layers(std::size_t capacity, const ball::descent_result& special)
            : layers_{std::vector<device::labelled<W>>(capacity), std::vector<device::labelled<W>>(capacity)},
              deltas_(capacity), special_{ball::special_constants(special)}
        {
        }

        void load(std::size_t layer, std::span<const ball::labelled_quadruple<W>> from)
        {
            std::ranges::transform(from, layers_[layer % 2].begin(), [](const ball::labelled_quadruple<W>& value) { return std::bit_cast<device::labelled<W>>(value); });
        }

        void expand(const ball::layer_step& step)
        {
            const descartes_layer_step launch = ball::launch_of(step);
            std::ranges::for_each(std::views::iota(step.first_candidate, step.first_candidate + step.candidates),
                [launch = launch, special = special_, parents = layers_[step.layer % 2].data(),
                    children = layers_[(step.layer + 1) % 2].data(), deltas = deltas_.data()](std::size_t g) {
                    device::expand<W>(launch, special, parents, children, deltas, g);
                });
            newest_ = step.layer + 1;
        }

        void store(std::size_t layer, std::span<ball::fixed_integer<W>> to) const
        {
            if (layer != newest_)
                throw std::logic_error{"only the newest layer's deltas are kept"};
            std::ranges::transform(deltas_ | std::views::take(to.size()), to.begin(),
                [](const device::coordinate<W>& value) { return std::bit_cast<ball::fixed_integer<W>>(value); });
        }
    };

    class kernel_copy_device
    {
    public:
        template<int W>
        [[nodiscard]] kernel_copy_record_layers<W> make_record_layers(std::size_t capacity, const ball::descent_result& special) const
        {
            return {capacity, special};
        }

        template<int W>
        [[nodiscard]] kernel_copy_coordinate_layers<W> make_coordinate_layers(
            std::size_t capacity, const ball::descent_result& special) const
        {
            return {capacity, special};
        }
    };

    // The concepts hold for every device; the CUDA one is checked without linking the library.
    static_assert(ball::layer_device<ball::reference_device, 1> && ball::layer_device<ball::reference_device, ball::MAX_WORDS>);
    static_assert(ball::layer_device<kernel_copy_device, 2>);
    static_assert(ball::layer_device<ball::cuda_device, 1> && ball::layer_device<ball::cuda_device, ball::MAX_WORDS>);
    static_assert(sizeof(device::record<3>) == sizeof(ball::record<3>) && sizeof(device::labelled<3>) == sizeof(ball::labelled_quadruple<3>));

    // The device program's records for an input, in storage of exactly m records.
    template<int W, typename Device>
    [[nodiscard]] std::vector<ball::record<W>> device_records(Device& on, const ball::quadruple<W>& b0, std::size_t radius)
    {
        std::vector<ball::record<W>> records(ball::entries_of(b0, radius));
        const std::random_access_iterator auto last = ball::build_ball_on(on, b0, radius, records);
        records.erase(last, records.end());
        return records;
    }

    template<typename Device>
    void check_records_on(checks& check, Device& on)
    {
        std::ranges::for_each(descartes_test::with_zero_orbit(), [check = std::ref(check), on = std::ref(on)](const input& entry) {
            ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, on = on, entry = std::cref(entry)]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                check.get().expect(device_records(on.get(), b0, entry.get().radius) == descartes_test::sequential_records(b0, entry.get().radius),
                    entry.get().name + ": (N_i)");
            });
        });
    }

    template<typename Device>
    void check_deltas_on(checks& check, Device& on)
    {
        std::ranges::for_each(descartes_test::with_zero_orbit(), [check = std::ref(check), on = std::ref(on)](const input& entry) {
            ball::with_width(ball::required_words(entry.b0, entry.radius), [check = check, on = on, entry = std::cref(entry)]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(entry.get().b0);
                std::vector<ball::fixed_integer<W>> deltas;
                ball::build_coordinate_ball_on(on.get(), b0, entry.get().radius, std::back_inserter(deltas));
                check.get().expect(deltas == descartes_test::sequential_deltas(b0, entry.get().radius), entry.get().name + ": delta_i");
            });
        });
    }

    const registration reference_device_gives_the_records{"the device program on the reference device gives (N_i)", [](checks& check) {
        ball::reference_device on;
        check_records_on(check, on);
    }};

    const registration kernel_copy_gives_the_records{"the device program on the library's kernel iteration gives (N_i)",
        [](checks& check) {
            kernel_copy_device on;
            check_records_on(check, on);
        }};

    const registration reference_device_gives_the_deltas{"the one-coordinate device program on the reference device gives delta_i",
        [](checks& check) {
            ball::reference_device on;
            check_deltas_on(check, on);
        }};

    const registration kernel_copy_gives_the_deltas{"the one-coordinate device program on the library's kernel iteration gives delta_i",
        [](checks& check) {
            kernel_copy_device on;
            check_deltas_on(check, on);
        }};

    const registration stale_deltas_are_refused{"the reference device keeps only the newest layer's deltas", [](checks& check) {
        const ball::quadruple<1> b0 = *ball::encoded<1>(descartes_test::exact(-1, 2, 2, 3));
        const ball::descent_result special = ball::descent(b0, 2);
        const ball::ball_layout layout{2, special};
        ball::reference_coordinate_layers<1> layers = ball::reference_device{}.make_coordinate_layers<1>(layout.layer_size(2), special);
        const std::array<ball::labelled_quadruple<1>, 1> root{{{b0, ball::ROOT_LABEL}}};
        layers.load(0, root);
        layers.expand(ball::whole_layer(layout, 0));
        std::vector<ball::fixed_integer<1>> deltas(layout.layer_size(1));
        check.throws<std::logic_error>([layers = std::cref(layers), deltas = std::span{deltas}] { layers.get().store(2, deltas); });
    }};
} // namespace
