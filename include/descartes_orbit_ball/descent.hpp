#ifndef DESCARTES_ORBIT_BALL_DESCENT_HPP
#define DESCARTES_ORBIT_BALL_DESCENT_HPP

#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/quadruple.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>

namespace descartes_orbit_ball
{
    // h_l, the number of candidates of a record of layer l: 4 at the root, 3 elsewhere.
    [[nodiscard]] constexpr int fanout(std::size_t layer) noexcept
    {
        return layer == 0 ? 4 : 3;
    }

    // j(s, e) = s + [s >= e], the label of the candidate with local number s of a record
    // with excluded label e (section M6).
    [[nodiscard]] constexpr int reflection_label(int local, int excluded) noexcept
    {
        return local + (local >= excluded ? 1 : 0);
    }

    // The local number s with j(s, e) = j of a label j != e: j - [j > e].
    [[nodiscard]] constexpr int local_number(int label, int excluded) noexcept
    {
        return label - (label > excluded ? 1 : 0);
    }

    // The set E of lemma M11: candidate numbers of layer l_* that are not new, ascending.
    // It has omega <= 2 elements (lemma M10).
    class [[nodiscard]] excluded_candidates
    {
    private:
        std::array<std::size_t, 2> numbers_{};
        std::size_t count_ = 0;

    public:
        // Appends a number larger than those already present.
        constexpr void append(std::size_t number)
        {
            if (count_ == numbers_.size() || (count_ != 0 && numbers_[count_ - 1] >= number))
                throw std::logic_error{"E holds at most two ascending numbers"};
            numbers_[count_++] = number;
        }

        // A view of the numbers, valid while this object lives.
        [[nodiscard]] constexpr std::span<const std::size_t> numbers() const& noexcept
        {
            return std::span<const std::size_t>{numbers_}.first(count_);
        }
        std::span<const std::size_t> numbers() const&& = delete;

        [[nodiscard]] constexpr bool operator==(const excluded_candidates& other) const noexcept
        {
            return std::ranges::equal(numbers(), other.numbers());
        }
    };

    // The result (l_*, omega, E) of descent(b0, d) (section M7); l_* is empty for infinity.
    struct [[nodiscard]] descent_result
    {
        std::optional<std::size_t> layer;
        int fixed_labels = 0;
        excluded_candidates excluded;

        [[nodiscard]] constexpr bool operator==(const descent_result& other) const = default;
    };

    // descent(b0, d) (section M7) for a Descartes quadruple b0 != b^(0) whose ball of
    // radius d has its coordinates in I_W.
    template<int W>
    descent_result descent(const quadruple<W>& b0, std::size_t radius)
    {
        // sigma keeps the sign of sigma(b0) on the whole orbit (lemma M9(a)).
        const int orientation = sum_sign(b0);
        constexpr std::ranges::iota_view<int, int> labels{0, LABELS};
        quadruple<W> current = b0;
        int previous_label = LABELS;
        std::size_t beta = 0;
        // The loop of the listing: one step of the descent per k.
        for (const std::size_t k : std::views::iota(std::size_t{0}, radius))
        {
            const fixed_integer<W> sigma = sum(current);
            std::array<fixed_integer<W>, LABELS> images;
            std::ranges::transform(labels, images.begin(), [current = std::cref(current), sigma = std::cref(sigma)](int j) {
                return reflected_coordinate(current.get(), sigma.get(), j);
            });
            const std::size_t base = static_cast<std::size_t>(fanout(k)) * beta;
            const std::predicate<int> auto fixed = [images = std::cref(images), current = std::cref(current)](int j) {
                return images.get()[j] == current.get()[j];
            };
            if (std::ranges::any_of(labels, fixed))
            {
                descent_result found{k, static_cast<int>(std::ranges::count_if(labels, fixed)), {}};
                std::ranges::for_each(labels | std::views::filter(fixed),
                    [excluded = std::ref(found.excluded), base = base, previous_label = previous_label](int j) {
                        excluded.get().append(base + static_cast<std::size_t>(local_number(j, previous_label)));
                    });
                return found;
            }
            // With c_j - (R_j c)_j = 2 (2 c_j - sigma), the proof of lemma M9 makes R_j
            // decreasing exactly when sgn sigma (c_j - (R_j c)_j) > 0. Both coordinates lie in
            // I_W, while sigma itself may not. At most one label decreases (lemma M9(c)).
            const std::input_iterator auto decreasing = std::ranges::find_if(labels,
                [images = std::cref(images), current = std::cref(current), orientation = orientation](int j) {
                    return orientation > 0 ? current.get()[j] > images.get()[j] : current.get()[j] < images.get()[j];
                });
            if (decreasing == labels.end())
                return {};
            current[*decreasing] = images[*decreasing];
            beta = base + static_cast<std::size_t>(local_number(*decreasing, previous_label));
            previous_label = *decreasing;
        }
        return {};
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_DESCENT_HPP
