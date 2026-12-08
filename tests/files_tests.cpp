#include "descartes_orbit_ball/blocks.hpp"
#include "descartes_orbit_ball/distributed.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/input_file.hpp"
#include "descartes_orbit_ball/reference_device.hpp"
#include "descartes_orbit_ball/result_file.hpp"
#include "descartes_orbit_ball/verification.hpp"

#include "command_line.hpp"
#include "measurement/network.hpp"

#include "harness.hpp"
#include "inputs.hpp"
#include "sequential_results.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace
{
    namespace ball = descartes_orbit_ball;
    using descartes_test::checks;
    using descartes_test::exact;
    using descartes_test::registration;

    // A directory of its own for a test's files, removed when the test ends.
    class scratch_directory
    {
    private:
        std::filesystem::path path_;

    public:
        explicit scratch_directory(std::string_view name)
        {
            std::string pattern = (std::filesystem::temp_directory_path() / ("descartes-test-" + std::string{name} + "-XXXXXX")).string();
            if (!::mkdtemp(pattern.data()))
                throw std::runtime_error{"cannot create a test directory"};
            try
            {
                path_ = pattern;
            }
            catch (...)
            {
                ::rmdir(pattern.c_str());
                throw;
            }
        }
        scratch_directory(const scratch_directory&) = delete;
        scratch_directory& operator=(const scratch_directory&) = delete;
        ~scratch_directory()
        {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
        }

        [[nodiscard]] std::filesystem::path file(std::string_view name) const { return path_ / name; }
    };

    const registration infiniband_counter_units_and_reset{"InfiniBand rates use four-octet counters; resets and missing data stay absent", [](checks& check) {
        const scratch_directory directory{"infiniband"};
        const auto port = directory.file("mlx4_0/ports/1");
        std::filesystem::create_directories(port / "counters");
        std::ofstream{port / "link_layer"} << "InfiniBand\n";
        std::ofstream{port / "counters/port_xmit_data"} << "100\n";
        std::ofstream{port / "counters/port_rcv_data"} << "200\n";
        descartes_apps::infiniband_probe probe{directory.file("")};
        std::ofstream{port / "counters/port_xmit_data"} << "150\n";
        std::ofstream{port / "counters/port_rcv_data"} << "300\n";
        const auto rate = probe.sample(2);
        check.require(rate.has_value(), "readable counter pair");
        check.equal(rate->sent_bytes_per_second, 100.0);
        check.equal(rate->received_bytes_per_second, 200.0);
        std::ofstream{port / "counters/port_xmit_data"} << "1\n";
        check.expect(!probe.sample(1), "reset is not an unsigned-underflow traffic spike");
        std::filesystem::remove(port / "counters/port_rcv_data");
        check.expect(!probe.sample(1), "unreadable counter is not zero traffic");
        descartes_apps::infiniband_probe absent{directory.file("absent")};
        check.expect(!absent.sample(1), "a host without counters has no network measurement");
    }};

    const registration input_file_round_trip{"an input file reads back as written", [](checks& check) {
        const ball::problem_input generated{exact(-13, 14, 39, 42), 12,
            ball::generation_record{1000, {0, 1}, 3, ball::big_integer{"-170141183460469231731687303715884105728"}, 18446744073709551615ULL,
                exact(-3, 5, 8, 8), 0}};
        const ball::problem_input control{exact(0, 0, 1, 1), 4, std::nullopt};
        std::ranges::for_each(std::array{generated, control}, [check = std::ref(check)](const ball::problem_input& input) {
            std::stringstream file;
            ball::write_input(file, input);
            check.get().expect(ball::read_input(file) == input, "the same input");
        });
    }};

    const registration malformed_inputs_are_refused{"a malformed input file is refused", [](checks& check) {
        const std::array<std::string_view, 7> files{
            "",
            "descartes-input 1\nroot 1 2 3\nradius 1\nwords 1\n",
            "descartes-input 1\nradius 1\nroot -1 2 2 3\nwords 1\n",
            "descartes-input 1\nroot -1 2 2 3\nradius 1\nwords 2\n",
            "descartes-input 1\nroot -1 2 2 3\nradius one\nwords 1\n",
            "descartes-input 1\nroot -1 2 2 3\nradius 40\nwords 1\n",
            "descartes-input 1\nroot -1 2 2 3\nradius 1\nwords 1\ngenerator packing-bound 10 steps 1 scale 1 seed 1\n"
            "chosen-root -1 2 2 3\nchosen-fixed-labels 1\n",
        };
        std::ranges::for_each(files, [check = std::ref(check)](std::string_view text) {
            check.get().throws<std::invalid_argument>([text = text] {
                std::istringstream file{std::string{text}};
                (void)ball::read_input(file);
            });
        });
    }};

    const registration malformed_result_shards_are_refused{"even empty result shards require the right rank, count and extent", [](checks& check) {
        const scratch_directory directory{"malformed"};
        const auto path = directory.file("empty.bin");
        const ball::quadruple<1> zero{};
        const ball::result_header header{{}, ball::RESULT_VERSION, 1, ball::result_kind::DELTAS, 2, 2, 2, 0, 0};
        const auto part = ball::process_file(path, 1);
        ball::write_result(ball::process_file(path, 0), header, std::span<const ball::fixed_integer<1>>{});
        const auto verify = [path = path, zero = zero] {
            return ball::verify_one(zero, 2, ball::read_result<ball::fixed_integer<1>, 1>(path, zero, 2, ball::result_kind::DELTAS));
        };
        ball::write_result(part, header, std::span<const ball::fixed_integer<1>>{});
        check.throws<std::runtime_error>(verify);
        auto second = header;
        second.rank = 1;
        const std::array wrong{ball::fixed_integer<1>{}};
        ball::write_result(part, second, std::span<const ball::fixed_integer<1>>{wrong});
        check.throws<std::runtime_error>(verify);
        ball::write_result(part, second, std::span<const ball::fixed_integer<1>>{});
        check.equal(verify(), ball::verdict::ACCEPTED);
        std::ofstream{part, std::ios::app | std::ios::binary}.put('\0');
        check.throws<std::runtime_error>(verify);
    }};

    const registration whole_result_reads_back{"a written result reads back once, in order, and verifies", [](checks& check) {
        const scratch_directory directory{"whole"};
        const ball::quadruple<1> b0 = *ball::encoded<1>(exact(15, 38, 110, 3));
        const std::vector<ball::record<1>> records = descartes_test::sequential_records(b0, 5);
        const ball::result_header header{{}, ball::RESULT_VERSION, 1, ball::result_kind::RECORDS, 5, 1, 1, 0, 0};
        ball::write_result(directory.file("ball.bin"), header, std::span<const ball::record<1>>{records});
        check.expect(std::ranges::equal(ball::read_result<ball::record<1>, 1>(directory.file("ball.bin"), b0, 5, ball::result_kind::RECORDS),
                         records),
            "the same records");
        check.expect(ball::verify(b0, 5, ball::read_result<ball::record<1>, 1>(directory.file("ball.bin"), b0, 5, ball::result_kind::RECORDS))
                == ball::verdict::ACCEPTED,
            "verify accepts the file");
        check.throws<std::runtime_error>([directory = std::cref(directory), b0 = b0] {
            std::ranges::for_each(ball::read_result<ball::fixed_integer<1>, 1>(directory.get().file("ball.bin"), b0, 5, ball::result_kind::DELTAS),
                [](const ball::fixed_integer<1>&) {});
        });
    }};

    const registration distributed_result_reads_in_record_order{
        "the files of the processes read back as (N_i) and delta_i, layer by layer in rank order", [](checks& check) {
            const scratch_directory directory{"distributed"};
            const ball::quadruple<1> b0 = *ball::encoded<1>(exact(-1, 2, 2, 3));
            const std::size_t radius = 5;
            const ball::distribution split{3, 2};
            ball::reference_device device;
            std::ranges::for_each(std::views::iota(std::size_t{0}, split.processes()), [b0 = b0, split = split, device = std::ref(device),
                                                                                         directory = std::cref(directory)](std::size_t rank) {
                std::vector<ball::record<1>> local(ball::process_entries(b0, radius, split, rank));
                ball::build_process_ball(device.get(), b0, radius, split, rank, local);
                ball::write_result(ball::process_file(directory.get().file("ball.bin"), rank),
                    ball::result_header{{}, ball::RESULT_VERSION, 1, ball::result_kind::RECORDS, radius, 3, 2, rank, 0},
                    std::span<const ball::record<1>>{local});
                std::vector<ball::fixed_integer<1>> deltas;
                ball::build_process_deltas(device.get(), b0, radius, split, rank, std::back_inserter(deltas));
                ball::write_result(ball::process_file(directory.get().file("deltas.bin"), rank),
                    ball::result_header{{}, ball::RESULT_VERSION, 1, ball::result_kind::DELTAS, radius, 3, 2, rank, 0},
                    std::span<const ball::fixed_integer<1>>{deltas});
            });
            check.expect(std::ranges::equal(ball::read_result<ball::record<1>, 1>(directory.file("ball.bin"), b0, radius, ball::result_kind::RECORDS),
                             descartes_test::sequential_records(b0, radius)),
                "(N_i)");
            check.expect(std::ranges::equal(ball::read_result<ball::fixed_integer<1>, 1>(directory.file("deltas.bin"), b0, radius,
                                                ball::result_kind::DELTAS),
                             descartes_test::sequential_deltas(b0, radius)),
                "delta_i");
        }};

    constexpr std::array<descartes_apps::option, 3> KNOWN{{
        {"radius", true, ""},
        {"fixed-labels", true, ""},
        {"gather", false, ""},
    }};

    [[nodiscard]] descartes_apps::command_line parsed(std::vector<std::string> words)
    {
        std::vector<char*> pointers = words | std::views::transform([](std::string& word) { return word.data(); }) | std::ranges::to<std::vector>();
        return descartes_apps::command_line{pointers, KNOWN};
    }

    const registration options_are_read{"options are read by name, with their values", [](checks& check) {
        const descartes_apps::command_line options = parsed({"--radius", "12", "--gather", "--fixed-labels", "0,1"});
        check.equal(options.get<std::size_t>("radius"), std::size_t{12});
        check.expect(options.has("gather"), "--gather");
        check.expect(options.get_list<int>("fixed-labels", "1") == std::vector<int>{0, 1}, "the list 0,1");
        check.expect(parsed({}).get_list<int>("fixed-labels", "1") == std::vector<int>{1}, "the default list");
        check.equal(parsed({}).get_or<std::size_t>("radius", 3), std::size_t{3});
    }};

    const registration bad_options_are_refused{"unknown, repeated, valueless and malformed options are refused", [](checks& check) {
        const std::array<std::vector<std::string>, 5> lines{{
            {"--radii", "3"},
            {"--radius", "3", "--radius", "4"},
            {"--radius"},
            {"radius", "3"},
            {"--gather", "yes"},
        }};
        std::ranges::for_each(lines, [check = std::ref(check)](const std::vector<std::string>& words) {
            check.get().throws<std::invalid_argument>([words = std::cref(words)] { (void)parsed(words.get()); });
        });
        check.throws<std::invalid_argument>([] { (void)parsed({"--radius", "12a"}).get<std::size_t>("radius"); });
        check.throws<std::invalid_argument>([] { (void)parsed({}).get<std::size_t>("radius"); });
    }};
} // namespace
