#include "../../include/descartes_orbit_ball/macos_compat.hpp"
#include "analysis/tables.hpp"
#include "analysis/output.hpp"
#include "json.hpp"

#include "descartes_orbit_ball/big_integer.hpp"
#include "descartes_orbit_ball/descent.hpp"
#include "descartes_orbit_ball/exact_quadruple.hpp"
#include "descartes_orbit_ball/layout.hpp"
#include "descartes_orbit_ball/properties.hpp"
#include "descartes_orbit_ball/records.hpp"
#include "descartes_orbit_ball/sequential.hpp"
#include "descartes_orbit_ball/structure.hpp"
#include "descartes_orbit_ball/width.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <print>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace descartes_apps::analysis
{
    namespace ball = descartes_orbit_ball;

    namespace
    {
        [[nodiscard]] std::string id_of(const ball::graph_vertex& vertex)
        {
            switch (vertex.kind)
            {
            case ball::vertex_kind::INPUT:
                return "b0";
            case ball::vertex_kind::OUTPUT:
                return std::format("N{}-{}", vertex.layer, vertex.number);
            default:
                return std::format("g{}-{}", vertex.layer, vertex.number);
            }
        }

        // The drawing rows: b0 and the root record first, then the computations of layer l and the
        // records they write, alternately.
        [[nodiscard]] std::size_t row_of(const ball::graph_vertex& vertex) noexcept
        {
            switch (vertex.kind)
            {
            case ball::vertex_kind::INPUT:
                return 0;
            case ball::vertex_kind::OUTPUT:
                return 2 * vertex.layer;
            default:
                return 2 * vertex.layer + 1;
            }
        }

        [[nodiscard]] constexpr std::string_view kind_name(ball::vertex_kind kind) noexcept
        {
            constexpr std::array<std::string_view, 4> NAMES{"input", "candidate", "repeat", "output"};
            return NAMES[static_cast<std::size_t>(kind)];
        }

        // Each element as one JSON line, separated by commas.
        template<std::ranges::input_range Elements, std::invocable<std::ranges::range_reference_t<Elements>> Line>
        void write_lines(std::ofstream& out, Elements&& elements, Line line)
        {
            using numbered = std::tuple<std::ranges::range_difference_t<Elements>, std::ranges::range_reference_t<Elements>>;
            std::ranges::for_each(descartes_compat::enumerate(elements), [out = std::ref(out), line = std::ref(line)](numbered element) {
                descartes_compat::print(out.get(), "{}    {}", std::get<0>(element) == 0 ? "" : ",\n", std::invoke(line.get(), std::get<1>(element)));
            });
            descartes_compat::println(out);
        }

        struct DrawingVertex
        {
            std::string id;
            std::size_t layer;
            std::string kind;
            std::string label;
            std::string phase;
        };

        struct DrawingArc
        {
            std::string source;
            std::string target;
            std::string operation;
        };

        struct Drawing
        {
            std::vector<DrawingVertex> vertices;
            std::vector<DrawingArc> arcs;

            void add_vertex(std::string id, std::size_t row, std::string label, std::string phase)
            {
                vertices.push_back({std::move(id), row, "precompute", std::move(label), std::move(phase)});
            }

            void connect(std::string source, std::string target, std::string operation = "параметры")
            {
                arcs.push_back({std::move(source), std::move(target), std::move(operation)});
            }
        };

        // Expand the actual descent's calls, including its early exits. Arithmetic within
        // one W-word operation stays grouped, just as it does inside a candidate vertex.
        template<int W>
        [[nodiscard]] std::size_t draw_preparation(const ball::quadruple<W>& b0, const ball::ball_layout& layout, Drawing& graph)
        {
            graph.vertices.push_back({"b0", 0, "input", "$b^0, d, W$", "descent"});
            if (layout.radius() == 0)
            {
                graph.add_vertex("initialize", 1, "Запись корня; $d=0$", "layout");
                graph.connect("b0", "initialize", "данные");
                return 2;
            }
            constexpr std::ranges::iota_view<int, int> labels{0, ball::LABELS};
            const int orientation = ball::sum_sign(b0);
            ball::quadruple<W> current = b0;
            int previous_label = ball::LABELS;
            std::size_t beta = 0;
            std::size_t row = 1;
            graph.add_vertex("state-0", row++, "$c^{(0)}=b^0$, $j^{(0)}=4$, $\\beta_0=0$; $\\operatorname{sgn}\\sigma(b^0)$", "descent");
            graph.connect("b0", "state-0", "данные");
            std::string state = "state-0";
            ball::descent_result found;
            for (const std::size_t k: std::views::iota(std::size_t{0}, layout.radius()))
            {
                const std::string sigma_id = std::format("sigma-{}", k);
                graph.add_vertex(sigma_id, row++, std::format("$\\sigma(c^{{({})}})$", k), "descent");
                graph.connect(state, sigma_id, "данные");
                const ball::fixed_integer<W> sigma = ball::sum(current);
                std::array<ball::fixed_integer<W>, ball::LABELS> images;
                std::ranges::transform(labels, images.begin(), [&current, &sigma](int j) {
                    return ball::reflected_coordinate(current, sigma, j);
                });
                std::ranges::for_each(labels, [&](int j) {
                    const std::string image_id = std::format("image-{}-{}", k, j);
                    graph.add_vertex(image_id, row, std::format("$(R_{} c^{{({})}})_{}$", j, k, j), "descent");
                    graph.connect(state, image_id, "данные");
                    graph.connect(sigma_id, image_id, std::format("$R_{}$", j));
                });
                ++row;
                const std::string fixed_id = std::format("fixed-{}", k);
                graph.add_vertex(fixed_id, row++, std::format("$\\Phi_{}$: неподвижные метки", k), "descent");
                std::ranges::for_each(labels, [&](int j) { graph.connect(std::format("image-{}-{}", k, j), fixed_id, "данные"); });
                graph.connect(state, fixed_id, "данные");
                const std::predicate<int> auto fixed = [&current, &images](int j) { return images[j] == current[j]; };
                if (std::ranges::any_of(labels, fixed))
                {
                    found = {k, static_cast<int>(std::ranges::count_if(labels, fixed)), {}};
                    std::ranges::for_each(labels | std::views::filter(fixed), [&](int j) {
                        found.excluded.append(static_cast<std::size_t>(ball::fanout(k)) * beta
                            + static_cast<std::size_t>(ball::local_number(j, previous_label)));
                    });
                    state = fixed_id;
                    break;
                }
                const std::string decreasing_id = std::format("decreasing-{}", k);
                graph.add_vertex(decreasing_id, row++, std::format("$\\Psi_{}$: убывающая метка", k), "descent");
                graph.connect(fixed_id, decreasing_id, "порядок");
                graph.connect("state-0", decreasing_id, "данные");
                if (state != "state-0")
                    graph.connect(state, decreasing_id, "данные");
                std::ranges::for_each(labels, [&](int j) { graph.connect(std::format("image-{}-{}", k, j), decreasing_id, "данные"); });
                const std::input_iterator auto decreasing = std::ranges::find_if(labels, [&](int j) {
                    return orientation > 0 ? current[j] > images[j] : current[j] < images[j];
                });
                if (decreasing == labels.end())
                {
                    state = decreasing_id;
                    break;
                }
                const std::string next_state = std::format("state-{}", k + 1);
                graph.add_vertex(next_state, row++, std::format("$c^{{({})}}$, $j^{{({})}}$, $\\beta_{}$", k + 1, k + 1, k + 1), "descent");
                graph.connect(decreasing_id, next_state, "порядок");
                graph.connect(state, next_state, "данные");
                graph.connect(std::format("image-{}-{}", k, *decreasing), next_state, "данные");
                current[*decreasing] = images[*decreasing];
                beta = static_cast<std::size_t>(ball::fanout(k)) * beta
                    + static_cast<std::size_t>(ball::local_number(*decreasing, previous_label));
                previous_label = *decreasing;
                state = next_state;
            }
            if (found != ball::descent(b0, layout.radius()))
                throw std::logic_error{"the drawing's descent disagrees with the algorithm"};
            graph.add_vertex("special", row++, std::format("$\\ell_*={}$, $\\omega={}$, $|E|={}$",
                found.layer ? std::to_string(*found.layer) : "\\infty", found.fixed_labels, found.excluded.numbers().size()), "descent");
            graph.connect(state, "special", "данные");
            if (found.layer)
                graph.connect(std::format("state-{}", *found.layer), "special", "данные");
            graph.connect("b0", "special", "параметры");
            const std::size_t size_row = row++;
            std::ranges::for_each(std::views::iota(std::size_t{0}, layout.radius() + 1), [&](std::size_t layer) {
                graph.add_vertex(std::format("size-{}", layer), size_row, std::format("$|L_{}|={}$", layer, layout.layer_size(layer)), "layout");
                graph.connect("special", std::format("size-{}", layer));
            });
            // ball_layout uses a sequential partial_sum after computing the layer sizes.
            std::ranges::for_each(std::views::iota(std::size_t{0}, layout.radius() + 1),
                [graph = std::ref(graph), row = std::ref(row), layout = std::cref(layout)](std::size_t layer) {
                const std::string prefix = std::format("prefix-{}", layer + 1);
                graph.get().add_vertex(prefix, row.get()++, std::format("$a_{}={}$: частичная сумма", layer + 1, layout.get().layer_start(layer + 1)), "layout");
                graph.get().connect(std::format("size-{}", layer), prefix, "данные");
                if (layer != 0)
                    graph.get().connect(std::format("prefix-{}", layer), prefix, "данные");
            });
            graph.add_vertex("storage", row++, "Подготовка двух буферов фронта", "layout");
            graph.connect(std::format("prefix-{}", layout.radius() + 1), "storage", "данные");
            graph.connect(std::format("size-{}", layout.radius()), "storage", "данные");
            graph.add_vertex("initialize", row++, "Инициализация корня и фронта $F_0$", "layout");
            graph.connect("storage", "initialize", "порядок");
            graph.connect("b0", "initialize", "данные");
            graph.connect("special", "initialize");
            return row;
        }

    } // namespace

    // W1 includes preparation and expansion. This orbit point takes two decreasing
    // reflections to reach (-1, 2, 2, 3), rather than stopping at the first check.
    void write_graph(const std::filesystem::path& directory, std::size_t radius)
    {
        const ball::exact_quadruple root{ball::big_integer{15}, ball::big_integer{38}, ball::big_integer{2}, ball::big_integer{3}};
        std::vector<ball::graph_vertex> vertices;
        std::vector<ball::graph_arc> arcs;
        Drawing graph;
        ball::with_width(ball::required_words(root, radius),
            [root = std::cref(root), radius, vertices = std::ref(vertices), arcs = std::ref(arcs), graph = std::ref(graph)]<int W>() {
                const ball::quadruple<W> b0 = *ball::encoded<W>(root.get());
                std::vector<ball::record<W>> storage(ball::entries_of(b0, radius));
                (void)ball::build_ball(b0, radius, storage);
                const ball::ball_layout layout{radius, ball::descent(b0, radius)};
                const std::size_t preparation_rows = draw_preparation(b0, layout, graph.get());
                ball::information_graph<W>(layout, storage,
                    std::back_inserter(vertices.get()), std::back_inserter(arcs.get()));
                std::ranges::for_each(vertices.get(), [&](const ball::graph_vertex& vertex) {
                    if (vertex.kind != ball::vertex_kind::INPUT)
                        graph.get().vertices.push_back({id_of(vertex), preparation_rows + row_of(vertex) + vertex.layer,
                            std::string{kind_name(vertex.kind)}, "", "expansion"});
                });
                std::ranges::for_each(arcs.get(), [&](const ball::graph_arc& arc) {
                    graph.get().connect(arc.source.kind == ball::vertex_kind::INPUT ? "initialize" : id_of(arc.source), id_of(arc.target),
                        arc.label ? std::format("$R_{}$", *arc.label) : std::string{"запись в результат"});
                });
                std::ranges::for_each(std::views::iota(std::size_t{0}, radius), [&](std::size_t layer) {
                    const std::string parameters = std::format("parameters-{}", layer);
                    graph.get().add_vertex(parameters, preparation_rows + 3 * layer,
                        std::format("$\\ell={}$, $a_{}$, $a_{}$, $h_{}$, $\\ell_*$, $E$", layer, layer, layer + 1, layer), "expansion");
                    graph.get().connect("special", parameters);
                    graph.get().connect(std::format("prefix-{}", layer + 1), parameters);
                    if (layer != 0)
                        graph.get().connect(std::format("prefix-{}", layer), parameters);
                    std::ranges::for_each(vertices.get() | std::views::filter([layer](const ball::graph_vertex& vertex) {
                        return vertex.layer == layer && (vertex.kind == ball::vertex_kind::CANDIDATE || vertex.kind == ball::vertex_kind::REPEAT);
                    }), [&](const ball::graph_vertex& vertex) { graph.get().connect(parameters, id_of(vertex)); });
                });
            });
        std::ofstream out = created(directory / "information-graph.json");
        descartes_compat::println(out, "{{\n  \"root\": \"{}\",\n  \"radius\": {},\n  \"scope\": \"layered construction: preparation and expansion\",\n  \"granularity\": \"grouped W-word operations, not unit-time vertices\",\n  \"vertices\": [", root_text(root), radius);
        write_lines(out, graph.vertices, [](const DrawingVertex& vertex) {
            return std::format("{{\"id\": \"{}\", \"layer\": {}, \"kind\": \"{}\", \"label\": \"{}\", \"phase\": \"{}\"}}",
                vertex.id, vertex.layer, vertex.kind, json_escaped(vertex.label), vertex.phase);
        });
        descartes_compat::println(out, "  ],\n  \"arcs\": [");
        write_lines(out, graph.arcs, [](const DrawingArc& arc) {
            return std::format("{{\"source\": \"{}\", \"target\": \"{}\", \"operation\": \"{}\"}}",
                arc.source, arc.target, arc.operation);
        });
        descartes_compat::println(out, "  ]\n}}");
        out.close();
    }

}
