// One iteration of the layer kernel (steps 12-16 of sections M7 and M8, step 14 of A3.3) in
// C++17 for nvcc 11.0. The arithmetic is callable on both the host and the device so that
// host tests exercise the same functions. --expt-relaxed-constexpr remains enabled for
// constexpr standard-library calls.
#ifndef DESCARTES_DEVICE_KERNEL_HPP
#define DESCARTES_DEVICE_KERNEL_HPP

#include "descartes_device/device.h"

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define DESCARTES_HOST_DEVICE __host__ __device__
#else
#define DESCARTES_HOST_DEVICE
#endif

namespace descartes_device
{
    // The 64-bit words of section M4.
    using word = std::uint64_t;

    inline constexpr int LABELS = 4;

    // A coordinate in W words of two's complement, least significant first.
    template<int W>
    struct coordinate
    {
        std::array<word, W> words;
    };

    template<int W>
    using quadruple = std::array<coordinate<W>, LABELS>;

    // A record (c, l, p, j) in 4W + 3 words (section A1).
    template<int W>
    struct record
    {
        quadruple<W> point;
        word distance;
        word parent;
        word label;
    };

    // A quadruple with its excluded label, 4W + 1 words (section A3.3).
    template<int W>
    struct labelled
    {
        quadruple<W> point;
        word excluded;
    };

    template<int W>
    DESCARTES_HOST_DEVICE constexpr void add(coordinate<W>& target, const coordinate<W>& addend) noexcept
    {
        word carry = 0;
        for (std::size_t k = 0; k != W; ++k)
        {
            const word partial = target.words[k] + addend.words[k];
            const word carried = partial + carry;
            carry = static_cast<word>(partial < addend.words[k]) + static_cast<word>(carried < partial);
            target.words[k] = carried;
        }
    }

    template<int W>
    DESCARTES_HOST_DEVICE constexpr void subtract(coordinate<W>& target, const coordinate<W>& subtrahend) noexcept
    {
        word borrow = 0;
        for (std::size_t k = 0; k != W; ++k)
        {
            const word partial = target.words[k] - subtrahend.words[k];
            const word borrowed = partial - borrow;
            borrow = static_cast<word>(target.words[k] < subtrahend.words[k]) + static_cast<word>(partial < borrow);
            target.words[k] = borrowed;
        }
    }

    template<int W>
    DESCARTES_HOST_DEVICE constexpr bool operator==(const coordinate<W>& left, const coordinate<W>& right) noexcept
    {
        for (std::size_t k = 0; k != W; ++k)
        {
            if (left.words[k] != right.words[k])
                return false;
        }
        return true;
    }

    // (R_j c)_j = 2 (sigma(c) - c_j) - c_j modulo 2^(64W) (section M1, lemma M6).
    template<int W>
    DESCARTES_HOST_DEVICE constexpr coordinate<W> reflected_coordinate(const quadruple<W>& c, int j) noexcept
    {
        coordinate<W> others = c[0];
        add(others, c[1]);
        add(others, c[2]);
        add(others, c[3]);
        subtract(others, c[j]);
        coordinate<W> image = others;
        add(image, others);
        subtract(image, c[j]);
        return image;
    }

    // pi_l(g) = g - [l = l_*] |{e in E : e < g}| (lemma M11).
    DESCARTES_HOST_DEVICE constexpr word position(const descartes_layer_step& step, const descartes_special& special, word candidate) noexcept
    {
        if (special.present == 0 || special.layer != step.layer)
            return candidate;
        word below = 0;
        for (word e = 0; e != special.count; ++e)
            below += static_cast<word>(special.numbers[e] < candidate);
        return candidate - below;
    }

    // The excluded label of a parent: a record's label word (4 at the root), or kept beside it.
    template<int W>
    DESCARTES_HOST_DEVICE constexpr word excluded_label(const record<W>& entry) noexcept
    {
        return entry.label;
    }

    template<int W>
    DESCARTES_HOST_DEVICE constexpr word excluded_label(const labelled<W>& entry) noexcept
    {
        return entry.excluded;
    }

    // The candidate g of a launch: its quadruple and label, the parent's index in layer l, and
    // whether it is new (C != c) (steps 13-15).
    template<int W>
    struct candidate_of
    {
        quadruple<W> point;
        int label;
        word parent_index;
        bool fresh;
    };

    // i = floor(g/h) - u, s = g mod h, j = j(s, e), C = R_j(c).
    template<int W, typename Parent>
    DESCARTES_HOST_DEVICE constexpr candidate_of<W> candidate(const descartes_layer_step& step, const Parent* parents, word g) noexcept
    {
        const Parent& parent = parents[g / step.fanout - step.parent_offset];
        const int local = static_cast<int>(g % step.fanout);
        const int excluded = static_cast<int>(excluded_label(parent));
        const int label = local + (local >= excluded ? 1 : 0);
        candidate_of<W> result{parent.point, label, g / step.fanout, false};
        const coordinate<W> image = reflected_coordinate(parent.point, label);
        result.fresh = !(image == parent.point[label]);
        result.point[label] = image;
        return result;
    }

    // Steps 12-16 of section M7 (18-22 of M8): a new candidate is written as
    // (C, l + 1, a_l + floor(g/h), j) at position pi_l(g) - v.
    template<int W>
    DESCARTES_HOST_DEVICE constexpr void expand(const descartes_layer_step& step, const descartes_special& special, const record<W>* parents,
        record<W>* children, coordinate<W>*, word g) noexcept
    {
        const candidate_of<W> next = candidate<W>(step, parents, g);
        if (next.fresh)
            children[position(step, special, g) - step.child_offset] =
                record<W>{next.point, step.layer + 1, step.layer_start + next.parent_index, static_cast<word>(next.label)};
    }

    // Step 14 of section A3.3 (20 of A3.4): a new candidate writes (C, j) and C_j.
    template<int W>
    DESCARTES_HOST_DEVICE constexpr void expand(const descartes_layer_step& step, const descartes_special& special, const labelled<W>* parents,
        labelled<W>* children, coordinate<W>* deltas, word g) noexcept
    {
        const candidate_of<W> next = candidate<W>(step, parents, g);
        if (!next.fresh)
            return;
        const word slot = position(step, special, g) - step.child_offset;
        children[slot] = labelled<W>{next.point, static_cast<word>(next.label)};
        deltas[slot] = next.point[next.label];
    }
} // namespace descartes_device

#undef DESCARTES_HOST_DEVICE

#endif // DESCARTES_DEVICE_KERNEL_HPP
