#ifndef DESCARTES_APPS_NETWORK_USAGE_HPP
#define DESCARTES_APPS_NETWORK_USAGE_HPP

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <ranges>
#include <string>
#include <vector>

namespace descartes_apps
{
    struct network_usage
    {
        double sent_bytes_per_second;
        double received_bytes_per_second;
    };

    // Node-wide InfiniBand counters, not bytes attributed to the benchmark process.
    // Linux exposes port_xmit_data/port_rcv_data in units of four octets.
    class infiniband_probe
    {
    private:
        struct Counters
        {
            std::uint64_t sent;
            std::uint64_t received;
        };

        struct Port
        {
            std::filesystem::path directory;
            std::optional<Counters> previous;
        };

        std::vector<Port> ports_;

    public:
        explicit infiniband_probe(const std::filesystem::path& root = "/sys/class/infiniband")
        {
            try
            {
                std::ranges::for_each(std::filesystem::directory_iterator{root}, [this](const auto& device) {
                    std::ranges::for_each(std::filesystem::directory_iterator{device.path() / "ports"}, [this](const auto& port) {
                        std::string layer;
                        if (std::ifstream{port.path() / "link_layer"} >> layer; layer == "InfiniBand")
                        {
                            const std::filesystem::path counters = port.path() / "counters";
                            if (const auto initial = read_(counters))
                                ports_.push_back({counters, initial});
                        }
                    });
                });
            }
            catch (const std::filesystem::filesystem_error&)
            {
                // Missing or inaccessible sysfs leaves the trace unavailable, not zero.
                ports_.clear();
            }
        }

        [[nodiscard]] std::optional<network_usage> sample(double seconds)
        {
            network_usage rate{};
            bool valid = !ports_.empty() && seconds > 0;
            std::ranges::for_each(ports_, [rate = std::ref(rate), valid = std::ref(valid), seconds](Port& port) {
                const auto current = read_(port.directory);
                if (seconds > 0 && current && port.previous && current->sent >= port.previous->sent && current->received >= port.previous->received)
                {
                    rate.get().sent_bytes_per_second += 4.0 * static_cast<double>(current->sent - port.previous->sent) / seconds;
                    rate.get().received_bytes_per_second += 4.0 * static_cast<double>(current->received - port.previous->received) / seconds;
                }
                else
                    valid.get() = false;
                port.previous = current;
            });
            return valid ? std::optional{rate} : std::nullopt;
        }

    private:
        [[nodiscard]] static std::optional<Counters> read_(const std::filesystem::path& directory)
        {
            Counters counts{};
            if (std::ifstream{directory / "port_xmit_data"} >> counts.sent && std::ifstream{directory / "port_rcv_data"} >> counts.received)
                return counts;
            return std::nullopt;
        }
    };
} // namespace descartes_apps

#endif // DESCARTES_APPS_NETWORK_USAGE_HPP
