// CUDA layer storage and stable-prefix expansion (M7, M8, A3.3, A3.4).
#include "context.hpp"
#include "descartes_device/kernel.hpp"

#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

using descartes_device::runtime::check;
using descartes_device::runtime::guarded;
using descartes_device::runtime::device_array;

namespace
{
    namespace device = descartes_device;
    using device::word;

    constexpr int MAX_WORDS = 32;

    template<int W, typename Entry>
    struct expansion
    {
        descartes_layer_step step;
        descartes_special special;
        const Entry* parents;
        Entry* children;
        device::coordinate<W>* deltas;

        __device__ void operator()(word g) const { device::expand<W>(step, special, parents, children, deltas, g); }
    };

    // Two layers F_l (slot l mod 2) and, for the one-coordinate program, Delta of the newest layer.
    template<int W, typename Entry>
    class layer_pair
    {
      public:
        using Input = Entry;
        using Output = std::conditional_t<std::is_same_v<Entry, device::labelled<W>>, device::coordinate<W>, Entry>;

    private:
        static constexpr bool HOLDS_DELTAS = std::is_same_v<Entry, device::labelled<W>>;

        descartes_context& context_;
        std::array<device_array<Entry>, 2> layers_;
        device_array<device::coordinate<W>> deltas_;
        descartes_special special_;
        word newest_ = 0;

    public:
        layer_pair(descartes_context& context, word capacity, const descartes_special& special)
            : context_{context}, layers_{{{context.device_blocks, capacity}, {context.device_blocks, capacity}}},
              deltas_{context.device_blocks, HOLDS_DELTAS ? capacity : 0}, special_{special}
        {
        }

        void load(word layer, const Input* entries, word count)
        {
            capacity_check_(count);
            if (count == 0)
                return;
            check(cudaMemcpyAsync(layers_[layer % 2].data(), entries, count * sizeof(Entry), cudaMemcpyHostToDevice,
                      context_.work.handle()),
                "descartes_load");
            context_.work.synchronize();
        }

        void expand(const descartes_layer_step& step)
        {
            if (step.candidates != 0)
                thrust::for_each_n(thrust::cuda::par.on(context_.work.handle()), thrust::counting_iterator<word>{step.first_candidate},
                    step.candidates,
                    expansion<W, Entry>{step, special_, layers_[step.layer % 2].data(), layers_[(step.layer + 1) % 2].data(),
                        deltas_.data()});
            newest_ = step.layer + 1;
        }

        void store(word layer, Output* entries, word count) const
        {
            capacity_check_(count);
            const Output* source = nullptr;
            if constexpr (HOLDS_DELTAS)
            {
                if (layer != newest_)
                    throw std::logic_error{"only the newest layer's deltas are on the device"};
                source = deltas_.data();
            }
            else
                source = layers_[layer % 2].data();
            if (count == 0)
                return;
            check(cudaMemcpyAsync(entries, source, count * sizeof(Output), cudaMemcpyDeviceToHost, context_.work.handle()), "descartes_store");
            context_.work.synchronize();
        }

    private:
        void capacity_check_(word count) const
        {
            if (count > layers_[0].size())
                throw std::length_error{"more entries than the layers hold"};
        }
    };

    // The layer pair of every compiled width and kind: alternative 2(W - 1) + kind + 1.
    template<typename Sequence>
    struct layer_variant;

    template<std::size_t... Index>
    struct layer_variant<std::index_sequence<Index...>>
    {
        using type = std::variant<std::monostate,
            layer_pair<static_cast<int>(Index / 2 + 1),
                std::conditional_t<Index % 2 == 0, device::record<Index / 2 + 1>, device::labelled<Index / 2 + 1>>>...>;
    };

    using any_layer_pair = layer_variant<std::make_index_sequence<2 * MAX_WORDS>>::type;

    template<std::size_t... Index>
    void emplace_pair(any_layer_pair& held, std::size_t chosen, descartes_context& context, word capacity,
        const descartes_special& special, std::index_sequence<Index...>)
    {
        const bool found = ((chosen == Index ? (held.template emplace<Index + 1>(context, capacity, special), true) : false) || ...);
        if (!found)
            throw std::invalid_argument{"no layers of that width are compiled"};
    }

} // namespace

struct descartes_layers
{
    any_layer_pair held;
};

extern "C" descartes_status descartes_layers_create(descartes_context* context, int words, descartes_layer_kind kind,
    std::uint64_t capacity, const descartes_special* special, descartes_layers** layers)
{
    return guarded("descartes_layers_create", [context, words, kind, capacity, special, layers] {
        if (words < 1 || words > MAX_WORDS || special->count > 2)
            throw std::invalid_argument{"a width outside 1..32 or more than two numbers in E"};
        // A unique_ptr, not try/catch with a rethrow: nvcc 11.0 stops with an internal error
        // ("error in verifying the lgenfe output") on a rethrow inside a lambda.
        std::unique_ptr<descartes_layers> created = std::make_unique<descartes_layers>();
        emplace_pair(created->held, 2 * static_cast<std::size_t>(words - 1) + (kind == DESCARTES_COORDINATES ? 1 : 0), *context,
            capacity, *special, std::make_index_sequence<2 * MAX_WORDS>{});
        *layers = created.release();
    });
}

extern "C" void descartes_layers_destroy(descartes_layers* layers)
{
    delete layers;
}

extern "C" descartes_status descartes_load(descartes_layers* layers, std::uint64_t layer, const void* entries, std::uint64_t count)
{
    return guarded("descartes_load", [layers, layer, entries, count] {
        std::visit([layer, entries, count](auto& pair) {
            using Pair = std::decay_t<decltype(pair)>;
            if constexpr (!std::is_same_v<Pair, std::monostate>)
                pair.load(layer, static_cast<const typename Pair::Input*>(entries), count);
        }, layers->held);
    });
}

extern "C" descartes_status descartes_expand(descartes_layers* layers, const descartes_layer_step* step)
{
    return guarded("descartes_expand", [layers, step] {
        std::visit([step](auto& pair) {
            if constexpr (!std::is_same<std::decay_t<decltype(pair)>, std::monostate>::value)
                pair.expand(*step);
        }, layers->held);
    });
}

extern "C" descartes_status descartes_store(descartes_layers* layers, std::uint64_t layer, void* entries, std::uint64_t count)
{
    return guarded("descartes_store", [layers, layer, entries, count] {
        std::visit([layer, entries, count](auto& pair) {
            using Pair = std::decay_t<decltype(pair)>;
            if constexpr (!std::is_same_v<Pair, std::monostate>)
                pair.store(layer, static_cast<typename Pair::Output*>(entries), count);
        }, layers->held);
    });
}
