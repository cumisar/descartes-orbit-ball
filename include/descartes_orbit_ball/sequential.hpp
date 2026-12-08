#ifndef DESCARTES_ORBIT_BALL_SEQUENTIAL_HPP
#define DESCARTES_ORBIT_BALL_SEQUENTIAL_HPP

#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/fixed_integer.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

namespace descartes_orbit_ball
{
    // Steps 4-7 of the sequential program without the key set (section M5): emit(j, R_j(c))
    // for every label j != e, in increasing order, whose reflection moves c. R_j changes
    // coordinate j only, so sigma is computed once and only coordinate j is compared.
    template<int W, typename Emit>
        requires std::invocable<Emit&, int, const quadruple<W>&>
    constexpr void expand(quadruple<W> c, word excluded, Emit emit)
    {
        const fixed_integer<W> sigma = sum(c);
        auto labels = std::views::iota(0, LABELS) | std::views::filter(
            [excluded = excluded](int j) { return static_cast<word>(j) != excluded; });
        std::ranges::for_each(labels, [c = std::ref(c), sigma = std::cref(sigma), emit = std::ref(emit)](int j) {
            auto& coordinates = c.get();
            const auto image = reflected_coordinate(coordinates, sigma.get(), j);
            if (image == coordinates[j])
                return;
            const auto kept = std::exchange(coordinates[j], image);
            std::invoke(emit, int{j}, std::as_const(coordinates));
            coordinates[j] = kept;
        });
    }

    // The number of records m: theorem M2 for b0 != b^(0), and the root alone otherwise.
    template<int W>
    [[nodiscard]] constexpr std::size_t entries_of(const quadruple<W>& b0, std::size_t radius)
    {
        if (b0 == quadruple<W>{})
            return 1;
        return ball_layout{radius, descent(b0, radius)}.entries();
    }

    // The sequential program without the key set (section M5). It writes the records
    // N_0, ..., N_{m-1} of B_d into the caller's range of at least m = entries_of(b0, d)
    // records, which is also its queue, and returns the end of what it wrote. The
    // coordinates of the ball must lie in I_W (lemma M7); throws std::length_error for a
    // shorter range.
    template<int W, std::ranges::random_access_range Destination>
        requires std::ranges::sized_range<Destination> && std::ranges::output_range<Destination, record<W>>
        && std::same_as<std::ranges::range_value_t<Destination>, record<W>>
        && std::convertible_to<std::ranges::range_reference_t<Destination>, const record<W>&>
    std::ranges::borrowed_iterator_t<Destination> build_ball(const quadruple<W>& b0, std::size_t radius, Destination&& destination)
    {
        if (static_cast<std::size_t>(std::ranges::size(destination)) < entries_of(b0, radius))
            throw std::length_error{"the destination holds fewer than m records"};
        const std::random_access_iterator auto first = std::ranges::begin(destination);
        std::random_access_iterator auto written = first;
        *written++ = root_record(b0);
        // The queue of the listing: records are appended behind the one being expanded.
        std::random_access_iterator auto next = first;
        while (next != written)
        {
            const record<W>& current = *next;
            if (current.distance < radius)
            {
                expand(current.coordinates, current.label,
                    [written = std::ref(written), parent = static_cast<word>(next - first), distance = current.distance + 1](
                        int j, const quadruple<W>& candidate) {
                        *written.get()++ = record<W>{candidate, distance, parent, static_cast<word>(j)};
                    });
            }
            ++next;
        }
        if constexpr (std::ranges::borrowed_range<Destination>)
            return written;
        else
            return std::ranges::dangling{};
    }

    // The same program giving the one-coordinate representation (lemma on the one-coordinate
    // representation, section A3): it writes delta_1, ..., delta_{m-1}, the coordinates replaced
    // by each record's last reflection, in record order, and returns the iterator past them.
    // Records are consumed in order, so it keeps the quadruples and excluded labels of the
    // current and the next layer only.
    template<int W, std::output_iterator<const fixed_integer<W>&> Out>
    Out build_coordinate_ball(const quadruple<W>& b0, std::size_t radius, Out out)
    {
        if (b0 == quadruple<W>{} || radius == 0)
            return out;
        const ball_layout layout{radius, descent(b0, radius)};
        // Layers do not shrink (proof of theorem A5): L_d is the largest.
        std::vector<labelled_quadruple<W>> current;
        std::vector<labelled_quadruple<W>> next;
        current.reserve(layout.layer_size(radius));
        next.reserve(layout.layer_size(radius));
        current.push_back({b0, ROOT_LABEL});
        const auto append = [next = std::ref(next), out = std::ref(out)](int j, const quadruple<W>& candidate) {
            next.get().push_back({candidate, static_cast<word>(j)});
            *out.get()++ = candidate[j];
        };
        std::ranges::for_each(std::views::iota(std::size_t{0}, radius),
            [current = std::ref(current), next = std::ref(next), append = append](std::size_t) {
                next.get().clear();
                std::ranges::for_each(current.get(), [append = append](const labelled_quadruple<W>& entry) {
                    expand(entry.coordinates, entry.excluded_label, append);
                });
                current.get().swap(next.get());
            });
        return out;
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_SEQUENTIAL_HPP
