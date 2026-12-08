#ifndef DESCARTES_ORBIT_BALL_VERIFICATION_HPP
#define DESCARTES_ORBIT_BALL_VERIFICATION_HPP

#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace descartes_orbit_ball
{
    // The answer of a check: the programs of test_generation answer "accept" or "reject".
    enum class [[nodiscard]] verdict
    {
        ACCEPTED,
        REJECTED,
    };

    namespace detail
    {
        // Step 6 of expand: the presented record is (C, t + 1, p, j).
        template<int W>
        struct record_comparison
        {
            [[nodiscard]] bool operator()(const record<W>& presented, const quadruple<W>& candidate, int j,
                std::size_t distance, std::size_t parent) const noexcept
            {
                return presented == record<W>{candidate, distance, parent, static_cast<word>(j)};
            }
        };

        // Step 6 of expand_one: the presented number is the coordinate j of C.
        template<int W>
        struct coordinate_comparison
        {
            [[nodiscard]] bool operator()(const fixed_integer<W>& presented, const quadruple<W>& candidate, int j,
                std::size_t, std::size_t) const noexcept
            {
                return presented == candidate[j];
            }
        };

        // The depth-first walk of expand and expand_one (sections 5 and 6 of test_generation)
        // with the variables the listings share between calls: the number i of the next
        // presented value, read once and in order, and the parent number p.
        template<std::input_iterator Iterator, std::sentinel_for<Iterator> Sentinel, typename Compare>
        class depth_first_check
        {
        private:
            Iterator next_;
            Sentinel end_;
            Compare compare_;
            std::size_t consumed_ = 1;
            std::size_t parent_ = 0;
            bool valid_ = true;

        public:
            depth_first_check(Iterator next, Sentinel end, Compare compare)
                : next_{std::move(next)}, end_{std::move(end)}, compare_{std::move(compare)}
            {
            }

            // i, the number of the next presented value.
            [[nodiscard]] std::size_t consumed() const noexcept { return consumed_; }

            [[nodiscard]] bool valid() const noexcept { return valid_; }

            [[nodiscard]] bool exhausted() const { return next_ == end_; }

            // p <- a (step 5 of verify).
            void restart_parents(std::size_t first_parent) noexcept { parent_ = first_parent; }

            // The active path stores only the next label at each depth. Reflecting twice
            // restores the coordinates and their sum (lemma M1).
            template<int W>
            void expand(quadruple<W>& c, std::span<int> next_labels)
            {
                fixed_integer<W> sigma = sum(c);
                const auto reflect = [c = std::ref(c), sigma = std::ref(sigma)](int j) {
                    auto& coordinate = c.get()[j];
                    const auto image = reflected_coordinate(c.get(), sigma.get(), j);
                    if (image == coordinate)
                        return false;
                    sigma.get() += image - coordinate;
                    coordinate = image;
                    return true;
                };
                const std::size_t target = next_labels.size() - 1;
                std::size_t depth = 0;
                next_labels.front() = 0;
                while (true)
                {
                    if (!valid_ || next_labels[depth] == LABELS)
                    {
                        if (depth == target)
                            ++parent_;
                        if (depth == 0)
                            return;
                        reflect(next_labels[--depth] - 1);
                        continue;
                    }
                    const int j = next_labels[depth]++;
                    const int excluded = depth == 0 ? LABELS : next_labels[depth - 1] - 1;
                    if (j == excluded || !reflect(j))
                        continue;
                    if (depth == target)
                    {
                        compare_next_(c, j, target + 1);
                        reflect(j);
                    }
                    else
                        next_labels[++depth] = 0;
                }
            }

        private:
            template<int W>
            void compare_next_(const quadruple<W>& candidate, int j, std::size_t distance)
            {
                valid_ = next_ != end_ && std::invoke(compare_, *next_, candidate, j, distance, parent_);
                if (!valid_)
                    return;
                ++next_;
                ++consumed_;
            }
        };

        // Steps 3-9 of verify and 2-6 of verify_one: a depth-first walk to depth l - 1 per
        // layer l, then acceptance when every presented value has been read.
        template<int W, typename Check>
        verdict walk_layers(Check& check, const quadruple<W>& b0, std::size_t radius)
        {
            if (b0 == quadruple<W>{})
                return check.exhausted() ? verdict::ACCEPTED : verdict::REJECTED;
            quadruple<W> current = b0;
            std::vector<int> next_labels(radius);
            std::size_t previous_start = 0;
            for (std::size_t layer = 1; check.valid() && layer <= radius; ++layer)
            {
                const std::size_t start = check.consumed();
                check.restart_parents(previous_start);
                check.expand(current, std::span{next_labels}.first(layer));
                previous_start = start;
            }
            return check.valid() && check.exhausted() ? verdict::ACCEPTED : verdict::REJECTED;
        }
    } // namespace detail

    // verify(b0, d, N^) (theorem 6 of test_generation): accepts exactly the records (N_i) of
    // the sequential program, reading each presented record once and in order. The
    // coordinates of the ball must lie in I_W.
    template<int W, std::ranges::input_range Records>
        requires std::same_as<std::ranges::range_value_t<Records>, record<W>>
    verdict verify(const quadruple<W>& b0, std::size_t radius, Records&& presented)
    {
        std::input_iterator auto next = std::ranges::begin(presented);
        const std::sentinel_for<decltype(next)> auto end = std::ranges::end(presented);
        if (next == end || *next != root_record(b0))
            return verdict::REJECTED;
        ++next;
        detail::depth_first_check check{std::move(next), end, detail::record_comparison<W>{}};
        return detail::walk_layers(check, b0, radius);
    }

    // verify_one(b0, d, delta^) (theorem 7 of test_generation): accepts exactly the numbers
    // delta_1, ..., delta_{m-1} of the one-coordinate representation.
    template<int W, std::ranges::input_range Numbers>
        requires std::same_as<std::ranges::range_value_t<Numbers>, fixed_integer<W>>
    verdict verify_one(const quadruple<W>& b0, std::size_t radius, Numbers&& presented)
    {
        detail::depth_first_check check{std::ranges::begin(presented), std::ranges::end(presented),
            detail::coordinate_comparison<W>{}};
        return detail::walk_layers(check, b0, radius);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_VERIFICATION_HPP
