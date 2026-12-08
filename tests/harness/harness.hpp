#ifndef DESCARTES_TEST_HARNESS_HPP
#define DESCARTES_TEST_HARNESS_HPP

#include <concepts>
#include <cstddef>
#include <exception>
#include <format>
#include <functional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>

// A test case is a namespace-scope `registration` whose body receives `checks`.
// Failed checks are reported with their location and the case goes on;
// `require` ends the case. `run` executes every registered case and returns
// the process exit status.
namespace descartes_test
{
    class checks
    {
    private:
        std::size_t passed_ = 0;
        std::size_t failed_ = 0;

    public:
        bool expect(bool condition, std::string_view what,
            std::source_location location = std::source_location::current());

        template<typename Actual, typename Expected>
            requires std::equality_comparable_with<const Actual&, const Expected&>
        bool equal(const Actual& actual, const Expected& expected,
            std::source_location location = std::source_location::current())
        {
            if (actual == expected)
                return record_pass_();
            record_failure_(std::format("expected {}, got {}", shown_(expected), shown_(actual)), location);
            return false;
        }

        void require(bool condition, std::string_view what,
            std::source_location location = std::source_location::current());

        template<std::derived_from<std::exception> Exception, typename Action>
            requires std::invocable<Action&>
        bool throws(Action&& action, std::source_location location = std::source_location::current())
        {
            try
            {
                (void)std::invoke(action);
            }
            catch (const Exception&)
            {
                return record_pass_();
            }
            catch (const std::exception& other)
            {
                record_failure_(std::format("threw another exception: {}", other.what()), location);
                return false;
            }
            record_failure_("did not throw", location);
            return false;
        }

        [[nodiscard]] std::size_t passed() const noexcept;
        [[nodiscard]] std::size_t failed() const noexcept;

    private:
        bool record_pass_() noexcept;
        void record_failure_(std::string_view message, std::source_location location);

        template<typename Value>
        [[nodiscard]] static std::string shown_(const Value& value)
        {
            if constexpr (std::formattable<Value, char>)
                return std::format("{}", value);
            else
                return "<value>";
        }
    };

    // Thrown by `require` to end the current case; caught by `run`.
    struct stopped
    {
    };

    using body = void (*)(checks&);

    struct registration
    {
        registration(std::string_view name, body test);
    };

    // Runs the cases whose names contain every argument (all cases without arguments).
    [[nodiscard]] int run(std::span<char* const> filters);
} // namespace descartes_test

#endif // DESCARTES_TEST_HARNESS_HPP
