#ifndef DESCARTES_TEST_ORACLE_HPP
#define DESCARTES_TEST_ORACLE_HPP

#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <vector>

// The program of section M2 with the key set H and without the return skip (step 5),
// over integers of any size: an oracle that uses none of the orbit's tree structure.
namespace descartes_test
{
    namespace ball = descartes_orbit_ball;

    struct oracle_record
    {
        ball::exact_quadruple coordinates;
        std::size_t distance;
        std::optional<std::size_t> parent;
        std::optional<int> label;
    };

    [[nodiscard]] inline std::vector<oracle_record> keyed_ball(const ball::exact_quadruple& b0, std::size_t radius)
    {
        std::vector<oracle_record> records{{b0, 0, std::nullopt, std::nullopt}};
        std::set<ball::exact_quadruple> keys{b0};
        // The queue of the listing: records appended while it is read.
        std::size_t i = 0;
        while (i != records.size())
        {
            if (records[i].distance < radius)
            {
                std::ranges::for_each(std::views::iota(0, ball::LABELS),
                    [records = std::ref(records), keys = std::ref(keys), i = i](int j) {
                        ball::exact_quadruple candidate = ball::reflected(records.get()[i].coordinates, j);
                        if (keys.get().insert(candidate).second)
                            records.get().push_back({std::move(candidate), records.get()[i].distance + 1, i, j});
                    });
            }
            ++i;
        }
        return records;
    }

    template<int W>
    ball::record<W> in_words(const oracle_record& entry)
    {
        const std::optional<ball::quadruple<W>> coordinates = ball::encoded<W>(entry.coordinates);
        if (!coordinates)
            throw std::out_of_range{"an oracle record exceeds I_W"};
        return {*coordinates, entry.distance, entry.parent ? *entry.parent : ball::ABSENT,
            entry.label ? static_cast<ball::word>(*entry.label) : ball::ROOT_LABEL};
    }

    template<int W>
    [[nodiscard]] std::vector<ball::record<W>> in_words(const std::vector<oracle_record>& records)
    {
        return records | std::views::transform([](const oracle_record& entry) { return in_words<W>(entry); })
            | std::ranges::to<std::vector>();
    }

    [[nodiscard]] inline ball::exact_quadruple exact(long long b0, long long b1, long long b2, long long b3)
    {
        return {ball::big_integer{b0}, ball::big_integer{b1}, ball::big_integer{b2}, ball::big_integer{b3}};
    }
} // namespace descartes_test

#endif // DESCARTES_TEST_ORACLE_HPP
