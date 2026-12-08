#include "harness.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <optional>
#include <print>
#include <ranges>
#include <string>
#include <vector>

namespace descartes_test
{
    namespace
    {
        struct test_case
        {
            std::string name;
            body test;
        };

        struct [[nodiscard]] tally
        {
            std::size_t cases = 0;
            std::size_t checked = 0;
            std::size_t failed_cases = 0;

            [[nodiscard]] friend tally operator+(const tally& left, const tally& right) noexcept
            {
                return {left.cases + right.cases, left.checked + right.checked, left.failed_cases + right.failed_cases};
            }
        };

        // A function-local static: registrations in other translation units may run
        // before any namespace-scope object of this one is initialised.
        std::vector<test_case>& registered()
        {
            static std::vector<test_case> cases;
            return cases;
        }

        [[nodiscard]] bool selected(std::string_view name, std::span<char* const> filters)
        {
            return std::ranges::all_of(filters, [name = name](const char* filter) {
                return name.contains(std::string_view{filter});
            });
        }

        // Runs one case and reports it; an escaping exception fails the case.
        tally run_case(const test_case& current)
        {
            checks check;
            std::optional<std::string> error;
            try
            {
                current.test(check);
            }
            catch (const stopped&)
            {
            }
            catch (const std::exception& exception)
            {
                error = exception.what();
            }
            catch (...)
            {
                error = "an exception not derived from std::exception";
            }
            const std::size_t checked = check.passed() + check.failed();
            if (check.failed() == 0 && !error)
            {
                std::println("ok      {} ({} checks)", current.name, check.passed());
                return {1, checked, 0};
            }
            if (error)
                std::println(stderr, "    escaped: {}", *error);
            std::println("FAILED  {} ({} of {} checks failed)", current.name, check.failed(), checked);
            return {1, checked, 1};
        }
    } // namespace

    bool checks::expect(bool condition, std::string_view what, std::source_location location)
    {
        if (condition)
            return record_pass_();
        record_failure_(what, location);
        return false;
    }

    void checks::require(bool condition, std::string_view what, std::source_location location)
    {
        if (!expect(condition, what, location))
            throw stopped{};
    }

    std::size_t checks::passed() const noexcept { return passed_; }

    std::size_t checks::failed() const noexcept { return failed_; }

    bool checks::record_pass_() noexcept
    {
        ++passed_;
        return true;
    }

    void checks::record_failure_(std::string_view message, std::source_location location)
    {
        ++failed_;
        std::println(stderr, "    {}:{}: {}", location.file_name(), location.line(), message);
    }

    registration::registration(std::string_view name, body test)
    {
        registered().push_back({std::string{name}, test});
    }

    int run(std::span<char* const> filters)
    {
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        const tally total = std::ranges::fold_left(registered() | std::views::filter([filters = filters](const test_case& item) {
            return selected(item.name, filters);
        }), tally{}, [](const tally& sum, const test_case& current) { return sum + run_case(current); });
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        std::println("{} cases, {} checks, {} failed cases, {:.3f} s", total.cases, total.checked, total.failed_cases,
            took.count());
        if (total.cases == 0)
        {
            std::println(stderr, "no test case matched the filters");
            return 1;
        }
        return total.failed_cases == 0 ? 0 : 1;
    }
} // namespace descartes_test
