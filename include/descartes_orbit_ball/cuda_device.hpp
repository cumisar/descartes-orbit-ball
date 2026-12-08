#ifndef DESCARTES_ORBIT_BALL_CUDA_DEVICE_HPP
#define DESCARTES_ORBIT_BALL_CUDA_DEVICE_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/device_interface.hpp"
#include "descartes_orbit_ball/heterogeneous.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <descartes_device/device.h>

#include <cstddef>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>

// The CUDA library seen from the host (device.h): a device owning its context, layers drawing
// device memory from it, and its pinned host memory as a memory resource, with the C
// interface's types restored.
namespace descartes_orbit_ball
{
    namespace detail
    {
        inline void check(const descartes_status& status)
        {
            if (status.code != 0)
                throw std::runtime_error{status.message};
        }

        struct context_release
        {
            void operator()(descartes_context* context) const noexcept { descartes_context_destroy(context); }
        };

        struct layers_release
        {
            void operator()(descartes_layers* layers) const noexcept { descartes_layers_destroy(layers); }
        };

        using ContextHandle = std::unique_ptr<descartes_context, context_release>;
        using layers_handle = std::unique_ptr<descartes_layers, layers_release>;

        [[nodiscard]] inline layers_handle create_layers(descartes_context& context, int words, descartes_layer_kind kind,
            std::size_t capacity, const descent_result& special)
        {
            const descartes_special constants = special_constants(special);
            descartes_layers* created = nullptr;
            check(descartes_layers_create(&context, words, kind, capacity, &constants, &created));
            return layers_handle{created};
        }

        // The layers of one kind: Entry goes to the device, Stored comes back from it.
        template<int W, descartes_layer_kind KIND, typename Entry, typename Stored>
        class cuda_layers
        {
        private:
            layers_handle layers_;

        public:
            cuda_layers(descartes_context& context, std::size_t capacity, const descent_result& special)
                : layers_{create_layers(context, W, KIND, capacity, special)}
            {
            }

            void load(std::size_t layer, std::span<const Entry> from)
            {
                check(descartes_load(layers_.get(), layer, from.data(), from.size()));
            }

            void expand(const layer_step& step)
            {
                const descartes_layer_step launch = launch_of(step);
                check(descartes_expand(layers_.get(), &launch));
            }

            void store(std::size_t layer, std::span<Stored> to)
            {
                check(descartes_store(layers_.get(), layer, to.data(), to.size()));
            }
        };
    } // namespace detail

    // Two layers of full records in device memory (section M7).
    template<int W>
    using cuda_record_layers = detail::cuda_layers<W, DESCARTES_RECORDS, record<W>, record<W>>;

    // Two layers of quadruples with excluded labels, and the newest layer's deltas (section A3.3).
    template<int W>
    using cuda_coordinate_layers = detail::cuda_layers<W, DESCARTES_COORDINATES, labelled_quadruple<W>, fixed_integer<W>>;

    // The context's pinned host memory: device copies reach it without staging.
    class pinned_memory_resource final : public std::pmr::memory_resource
    {
    private:
        descartes_context* context_;

    public:
        explicit pinned_memory_resource(descartes_context& context) noexcept : context_{&context} {}

    private:
        void* do_allocate(std::size_t bytes, std::size_t alignment) override
        {
            void* memory = nullptr;
            const descartes_status status = descartes_pinned_allocate(context_, bytes, alignment, &memory);
            if (status.code != 0)
                throw std::bad_alloc{};
            return memory;
        }

        void do_deallocate(void* memory, std::size_t bytes, std::size_t alignment) override
        {
            descartes_pinned_free(context_, memory, bytes, alignment);
        }

        bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
    };

    // A CUDA device for a run. Release layers and pinned allocations before moving or
    // destroying their owner. The caller keeps this context's GPU current for CUDA operations.
    class cuda_device
    {
    private:
        detail::ContextHandle context_;
        pinned_memory_resource host_memory_;

    public:
        // explicit: a number is not a device; it only names one.
        explicit cuda_device(int ordinal) : context_{create_(ordinal)}, host_memory_{*context_} {}

        [[nodiscard]] descartes_device_information describe() const
        {
            descartes_device_information information{};
            detail::check(descartes_describe(context_.get(), &information));
            return information;
        }

        // The device's load now; empty where NVML cannot measure it.
        [[nodiscard]] std::optional<descartes_device_load> load() const noexcept
        {
            descartes_device_load measured{};
            if (descartes_measure_load(context_.get(), &measured).code != 0)
                return std::nullopt;
            return measured;
        }

        // Pinned host memory, for destinations the device writes into.
        [[nodiscard]] std::pmr::memory_resource& host_memory() & noexcept { return host_memory_; }
        std::pmr::memory_resource& host_memory() && = delete;

        template<int W>
        [[nodiscard]] cuda_record_layers<W> make_record_layers(std::size_t capacity, const descent_result& special) &
        {
            return {*context_, capacity, special};
        }

        template<int W>
        [[nodiscard]] cuda_coordinate_layers<W> make_coordinate_layers(std::size_t capacity, const descent_result& special) &
        {
            return {*context_, capacity, special};
        }

    private:
        [[nodiscard]] static detail::ContextHandle create_(int ordinal)
        {
            descartes_context* created = nullptr;
            const descartes_status status = descartes_context_create(ordinal, &created);
            detail::ContextHandle context{created};
            detail::check(status);
            return context;
        }
    };
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_CUDA_DEVICE_HPP
