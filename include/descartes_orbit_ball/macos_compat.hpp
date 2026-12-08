#ifndef DESCARTES_MACOS_COMPAT_HPP
#define DESCARTES_MACOS_COMPAT_HPP
#include <coroutine>
#include <exception>
#include <format>
#include <iterator>
#include <memory>
#include <ostream>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <array>

namespace descartes_compat {
template<class... A> void print(std::ostream& out, std::format_string<A...> fmt, A&&... args) {
    out << std::format(fmt, std::forward<A>(args)...);
}
template<class... A> void println(std::ostream& out, std::format_string<A...> fmt, A&&... args) {
    descartes_compat::print(out, fmt, std::forward<A>(args)...);
    out.put('\n');
}
inline void println(std::ostream& out) { out.put('\n'); }

template<std::ranges::viewable_range R> constexpr auto enumerate(R&& r) {
    using D = std::ranges::range_difference_t<R>;
    return std::views::zip(std::views::iota(D{0}), std::forward<R>(r));
}
// All Cartesian products in this project consist of sized random-access ranges.
// Keep the product lazy, with the last input varying fastest.
template<class Tuple, std::size_t... I>
constexpr auto product_at(const Tuple& ranges, const std::array<std::size_t, sizeof...(I)>& strides,
                          std::size_t flat, std::index_sequence<I...>) {
    return std::tuple<decltype(std::ranges::begin(std::get<I>(ranges))[0])...>{
        std::ranges::begin(std::get<I>(ranges))[(flat / strides[I]) % std::ranges::size(std::get<I>(ranges))]...};
}
template<std::ranges::viewable_range... R> constexpr auto cartesian_product(R&&... r) {
    auto ranges = std::tuple{std::views::all(std::forward<R>(r))...};
    const auto sizes = std::apply([](const auto&... x) {
        return std::array<std::size_t, sizeof...(R)>{static_cast<std::size_t>(std::ranges::size(x))...};
    }, ranges);
    std::array<std::size_t, sizeof...(R)> strides{};
    std::size_t count = 1;
    for (std::size_t i = sizeof...(R); i != 0; --i) { strides[i-1] = count; count *= sizes[i-1]; }
    return std::views::iota(std::size_t{0}, count) | std::views::transform(
        [ranges = std::move(ranges), strides](std::size_t flat) {
            return product_at(ranges, strides, flat, std::index_sequence_for<R...>{});
        });
}
// Minimal single-pass coroutine for the project's const-reference result streams.
template<class Ref> class generator {
    static_assert(std::is_lvalue_reference_v<Ref>);
    using T = std::remove_reference_t<Ref>;
public:
    struct promise_type;
    using handle = std::coroutine_handle<promise_type>;
    struct promise_type {
        T* current = nullptr;
        std::exception_ptr error;
        generator get_return_object() { return generator(handle::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(Ref value) noexcept { current = std::addressof(value); return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    class iterator {
        handle h_{};
    public:
        using iterator_concept = std::input_iterator_tag;
        using value_type = std::remove_cv_t<T>;
        using difference_type = std::ptrdiff_t;
        iterator() = default;
        explicit iterator(handle h) : h_(h) {}
        Ref operator*() const { return *h_.promise().current; }
        iterator& operator++() { h_.resume(); if (h_.done() && h_.promise().error) std::rethrow_exception(h_.promise().error); return *this; }
        void operator++(int) { ++*this; }
        bool operator==(std::default_sentinel_t) const noexcept { return !h_ || h_.done(); }
    };
private:
    handle h_{};
    explicit generator(handle h) : h_(h) {}
public:
    generator(generator&& other) noexcept : h_(std::exchange(other.h_, {})) {}
    generator(const generator&) = delete;
    generator& operator=(generator&& other) noexcept { if (this != &other) { if (h_) h_.destroy(); h_ = std::exchange(other.h_, {}); } return *this; }
    ~generator() { if (h_) h_.destroy(); }
    iterator begin() { iterator it{h_}; if (h_ && !h_.done()) ++it; return it; }
    std::default_sentinel_t end() const noexcept { return {}; }
};
} // namespace descartes_compat
#endif
