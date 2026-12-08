#ifndef DESCARTES_ORBIT_BALL_RESULT_FILE_HPP
#define DESCARTES_ORBIT_BALL_RESULT_FILE_HPP

#include "macos_compat.hpp"
#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/detail/process_layout.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/records.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// A result as a binary file: a header, then the records (4W + 3 words each, section A1) or the
// deltas (W words each, section A3) in the machine's word order. A process of the distributed
// program without the gather writes FILE.r, its blocks by layer and then position.
namespace descartes_orbit_ball
{
    struct [[nodiscard]] result_header
    {
        std::array<char, 8> magic;
        word version;
        word words;
        result_kind kind;
        word radius;
        // P and c of the distribution, and the writer's rank; 1, 1, 0 for a whole result.
        word processes;
        word balance;
        word rank;
        word count;

        [[nodiscard]] bool operator==(const result_header& other) const = default;
    };

    inline constexpr std::array<char, 8> RESULT_MAGIC{'D', 'E', 'S', 'C', 'B', 'A', 'L', 'L'};
    inline constexpr word RESULT_VERSION = 1;

    // An open C stream: fread and fwrite take the values themselves, with no cast to bytes.
    class binary_file
    {
    private:
        struct closer
        {
            void operator()(std::FILE* file) const noexcept { std::fclose(file); }
        };

        std::unique_ptr<std::FILE, closer> file_;
        std::filesystem::path path_;

    public:
        // mode "rb" or "wb"; throws std::runtime_error when the file cannot be opened.
        binary_file(const std::filesystem::path& path, const char* mode) : file_{std::fopen(path.c_str(), mode)}, path_{path}
        {
            if (!file_)
                throw std::runtime_error{"cannot open " + path.string()};
        }

        template<typename Value>
            requires std::is_trivially_copyable_v<Value>
        void write(std::span<const Value> values)
        {
            if (!values.empty() && std::fwrite(values.data(), sizeof(Value), values.size(), file_.get()) != values.size())
                throw std::runtime_error{"cannot write " + path_.string()};
        }

        // Reads exactly values.size() values; throws std::runtime_error at an early end.
        template<typename Value>
            requires std::is_trivially_copyable_v<Value>
        void read(std::span<Value> values)
        {
            if (!values.empty() && std::fread(values.data(), sizeof(Value), values.size(), file_.get()) != values.size())
                throw std::runtime_error{"cannot read " + path_.string() + ": it ends early"};
        }

        // Reads one header and checks its magic and version.
        [[nodiscard]] result_header header()
        {
            result_header read_header{};
            read(std::span{&read_header, 1});
            if (read_header.magic != RESULT_MAGIC || read_header.version != RESULT_VERSION)
                throw std::runtime_error{path_.string() + " is not a Descartes result file"};
            return read_header;
        }

        void require_end()
        {
            if (std::fgetc(file_.get()) != EOF || std::ferror(file_.get()))
                throw std::runtime_error{"unexpected data or read error at the end of " + path_.string()};
        }

        void close()
        {
            if (auto* file = file_.release(); file && std::fclose(file) != 0)
                throw std::runtime_error{"cannot finish writing " + path_.string()};
        }
    };

    // The file of process r of a distributed result: FILE.r.
    [[nodiscard]] inline std::filesystem::path process_file(const std::filesystem::path& path, std::size_t rank)
    {
        return path.string() + "." + std::to_string(rank);
    }

    // Writes a header and the values; the file is complete when this returns.
    template<typename Value>
        requires std::is_trivially_copyable_v<Value>
    void write_result(const std::filesystem::path& path, result_header header, std::span<const Value> values)
    {
        header.magic = RESULT_MAGIC;
        header.version = RESULT_VERSION;
        header.count = values.size();
        binary_file file{path, "wb"};
        file.write(std::span<const result_header>{&header, 1});
        file.write(values);
        file.close();
    }

    namespace detail
    {
        // The values read in chunks of this many, so that a file of any size needs one buffer.
        inline constexpr std::size_t CHUNK = std::size_t{1} << 16;

        template<typename Value>
        descartes_compat::generator<const Value&> read_values(binary_file& file, std::size_t count, std::vector<Value>& buffer)
        {
            std::size_t left = count;
            while (left != 0)
            {
                const std::span<Value> chunk = std::span{buffer}.first(std::min(left, buffer.size()));
                file.read(chunk);
                left -= chunk.size();
                for (const auto& value : chunk) co_yield value;
            }
        }

        inline void require_header(const result_header& found, const result_header& expected, const std::filesystem::path& path)
        {
            if (found.words != expected.words || found.kind != expected.kind || found.radius != expected.radius
                || found.processes != expected.processes || found.balance != expected.balance || found.rank != expected.rank
                || found.count != expected.count)
                throw std::runtime_error{path.string() + " belongs to another result"};
        }
    } // namespace detail

    // The values of a result in record order, each read once: from FILE when it exists, otherwise
    // from FILE.0, ..., FILE.(P-1), the blocks of each layer taken in rank order (theorem M5).
    // b0 and d must be those of the result; its header must say W words and `kind`.
    template<typename Value, int W>
    descartes_compat::generator<const Value&> read_result(std::filesystem::path path, quadruple<W> b0, std::size_t radius, result_kind kind)
    {
        const bool zero = b0 == quadruple<W>{};
        const ball_layout layout{zero ? 0 : radius, zero ? descent_result{} : descent(b0, radius)};
        const std::size_t first_layer = kind == result_kind::DELTAS ? 1 : 0;
        result_header expected{{}, RESULT_VERSION, static_cast<word>(W), kind, radius, 1, 1, 0, layout.entries() - first_layer};
        std::vector<Value> buffer(detail::CHUNK);
        if (std::filesystem::exists(path))
        {
            binary_file file{path, "rb"};
            const result_header header = file.header();
            detail::require_header(header, expected, path);
            for (const auto& value : detail::read_values<Value>(file, header.count, buffer)) co_yield value;
            file.require_end();
            co_return;
        }
        const auto first_path = process_file(path, 0);
        binary_file first{first_path, "rb"};
        const result_header header = first.header();
        const distribution split{header.processes, header.balance};
        expected.processes = split.processes();
        expected.balance = split.balance();
        const auto part_header = [expected = expected, first_layer = first_layer](std::size_t rank, const process_layout& place) {
            auto part = expected;
            part.rank = rank;
            part.count = place.entries() - place.offset(first_layer);
            return part;
        };
        const process_layout first_place{layout, split, 0};
        detail::require_header(header, part_header(0, first_place), first_path);
        std::vector<std::pair<binary_file, process_layout>> parts;
        parts.emplace_back(std::move(first), first_place);
        std::ranges::for_each(std::views::iota(std::size_t{1}, split.processes()),
            [parts = std::ref(parts), path = std::cref(path), layout = std::cref(layout), split = split, part_header = part_header](std::size_t rank) {
                const auto name = process_file(path.get(), rank);
                binary_file file{name, "rb"};
                const process_layout place{layout.get(), split, rank};
                detail::require_header(file.header(), part_header(rank, place), name);
                parts.get().emplace_back(std::move(file), place);
            });
        // A coroutine must yield its chunks in layer and rank order.
        for (const std::size_t layer : std::views::iota(first_layer, layout.radius() + 1))
        {
            for (auto& [file, where] : parts)
                for (const auto& value : detail::read_values<Value>(file, where.block(layer).size(), buffer)) co_yield value;
        }
        std::ranges::for_each(parts, &binary_file::require_end, &std::pair<binary_file, process_layout>::first);
    }
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_RESULT_FILE_HPP
