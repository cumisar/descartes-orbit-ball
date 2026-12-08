#!/usr/bin/env python3
"""Draw the Descartes plots from saved tables; compute no model values.

C++ programs write every count, bound and prediction; the collectors write the
timings and resource traces. This script reads those tables, reduces repeated
samples to block medians, interquartile ranges and paired ratios, and draws.
A plot whose input does not exist is reported as missing in status.json.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from functools import wraps
from itertools import islice
from pathlib import Path
from textwrap import fill

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
PROGRAMS = {"sequential", "cuda", "cuda_mpi"}
OUTPUTS = ("full", "coordinate")
VARIANTS = [
    ("sequential", "full"),
    ("cuda", "full"),
    ("cuda", "coordinate"),
    ("cuda_mpi", "full"),
    ("cuda_mpi", "coordinate"),
]
LABELS = {
    ("sequential", "full"): "Последовательная",
    ("cuda", "full"): "CUDA",
    ("cuda", "coordinate"): "CUDA, одна координата",
    ("cuda_mpi", "full"): "MPI + CUDA",
    ("cuda_mpi", "coordinate"): "MPI + CUDA, одна координата",
}
PHASES = [
    ("prepare_seconds", "Работа хоста вне CUDA и MPI"),
    ("kernel_seconds", "Ядра GPU"),
    ("transfer_seconds", "Обмен узла с GPU"),
    ("network_seconds", "Сеть"),
]
DATA_KINDS = {"input", "output"}
ROOT_KEYS = ["family", "seed", "walk_steps"]
NAMES = {
    "family": "семейство",
    "seed": "зерно",
    "walk_steps": "шагов блуждания",
    "scale": "масштаб",
    "radius": "радиус",
    "output": "вывод",
    "full": "полные записи",
    "coordinate": "одна координата",
}
BEST = "; P для MPI + CUDA \u2014 минимум на наибольшем входе среди общих P"
MARKERS = ["o", "s", "^", "D", "v"]
MODES = {
    "local": {"source": "локальный компьютер", "ranks": "Последовательный CPU, P = 1"},
    "server": {"source": "Ломоносов-2", "ranks": "Узлов P, по одному процессу на узел"},
}
SOURCES = {
    "article-structure.csv": "descartes_tables",
    "information-graph.json": "descartes_tables",
    "memory.csv": "descartes_tables",
    "cuda-memory.csv": "descartes_tables --plot-input",
    "samples.csv": "the benchmark collector of a local or server run",
    "usage.csv": "the resource sampler of a benchmark run",
    "process-times.csv": "the per-process timer of the builders",
    "monitoring.csv": "the Lomonosov-2 monitoring export of a server run",
    "analytical.csv": (
        "descartes_tables --analytical with independent rates from descartes_calibrate"
    ),
}


class Missing(Exception):
    """A plot input does not exist yet; this is not an error."""


class Invalid(Exception):
    """An input exists but does not have the documented form."""


def read_table(path, required=()):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise Invalid(f"{path}: no rows")
    absent = [name for name in required if name not in rows[0]]
    if absent:
        raise Invalid(f"{path}: no column {', '.join(absent)}")
    return rows


def number(row, key, path, kind=float, minimum=None):
    text = row.get(key)
    try:
        result = kind(text)
    except (TypeError, ValueError):
        raise Invalid(f"{path}: {key}={text!r} is not a number") from None
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise Invalid(f"{path}: {key}={text!r} is out of range")
    return result


def optional_number(row, key, path, kind=float):
    return None if row.get(key) in (None, "") else number(row, key, path, kind, 0)


def spread(values):
    """Median and inclusive quartiles, including a single-block collection."""
    center = statistics.median(values)
    if len(values) == 1:
        return center, center, center
    lower, _, upper = statistics.quantiles(values, method="inclusive")
    return center, lower, upper


def weighted_mean(points, field):
    """Time-weighted mean of a sampled trace; None without two valid samples."""
    total = duration = 0.0
    for previous, point in zip(points, islice(points, 1, None)):
        delta = point["elapsed_seconds"] - previous["elapsed_seconds"]
        if point.get(field) is not None and delta > 0:
            total += delta * point[field]
            duration += delta
    return total / duration if duration else None


def case_facts(row, path):
    facts = {
        "radius": number(row, "radius", path, int, 0),
        "entries": number(row, "entries", path, int, 1),
    }
    for key in ["family", "scale", "seed", "walk_steps", "study"]:
        if row.get(key):
            facts[key] = row[key]
    for key in ["words", "work", "candidates"]:
        if row.get(key) not in (None, ""):
            facts[key] = number(row, key, path, int, 0)
    return facts


def configuration_key(row):
    """Identity shared by measured and analytical rows with parsed rank counts."""
    return row["case"], row["backend"], row["output"], row["ranks"]


def summarize(samples):
    """Block medians per configuration; speedup pairs blocks of one collection."""
    facts, blocks, phases, seen = {}, defaultdict(list), defaultdict(list), set()
    for job, path, row in samples:
        backend, output = row["backend"], row.get("output") or "full"
        if (
            backend not in PROGRAMS
            or output not in OUTPUTS
            or (backend == "sequential" and output != "full")
        ):
            raise Invalid(f"{path}: unknown program {backend} with output {output}")
        ranks = number(row, "ranks", path, int, 1)
        if backend != "cuda_mpi" and ranks != 1:
            raise Invalid(f"{path}: {backend} runs as one process")
        block, sample = number(row, "block", path, int, 0), number(row, "sample", path, int, 0)
        seconds = number(row, "seconds", path)
        if seconds <= 0:
            raise Invalid(f"{path}: nonpositive time")
        key = (job, row["case"], backend, output, ranks)
        if key + (block, sample) in seen:
            raise Invalid(f"{path}: repeated sample {key[1:] + (block, sample)}")
        seen.add(key + (block, sample))
        current = case_facts(row, path)
        if facts.setdefault((job, row["case"]), current) != current:
            raise Invalid(f"{path}: input {row['case']} changes its radius or counts")
        blocks[key + (block,)].append(seconds)
        for column, _ in PHASES:
            value = optional_number(row, column, path)
            if value is not None:
                phases[key + (column, block)].append(value)
    medians = defaultdict(dict)
    for key, values in blocks.items():
        medians[key[:-1]][key[-1]] = statistics.median(values)
    rows = []
    for key in sorted(medians):
        job, case, backend, output, ranks = key
        times = medians[key]
        reference = medians.get((job, case, "sequential", "full", 1), {})
        ratios = [reference[block] / time for block, time in times.items() if block in reference]
        seconds, seconds_q1, seconds_q3 = spread(list(times.values()))
        row = dict(
            job=job,
            case=case,
            backend=backend,
            output=output,
            ranks=ranks,
            **facts[(job, case)],
            blocks=len(times),
            seconds=seconds,
            seconds_q1=seconds_q1,
            seconds_q3=seconds_q3,
            paired_blocks=len(ratios),
            speedup=None,
            speedup_q1=None,
            speedup_q3=None,
        )
        if ratios:
            row["speedup"], row["speedup_q1"], row["speedup_q3"] = spread(ratios)
        for column, _ in PHASES:
            values = [
                statistics.median(phases[key + (column, block)])
                for block in times
                if phases.get(key + (column, block))
            ]
            if values:
                row[column] = statistics.median(values)
        row["block_medians"] = times
        rows.append(row)
    return rows


def cached_input(loader):
    """Read each input once, retaining failures so plots share one diagnostic."""

    @wraps(loader)
    def load(data):
        key = loader.__name__
        if key not in data.cache:
            try:
                data.cache[key] = loader(data)
            except (Missing, Invalid) as reason:
                data.cache[key] = reason
                if isinstance(reason, Invalid) and str(reason) not in data.errors:
                    data.errors.append(str(reason))
        result = data.cache[key]
        if isinstance(result, Exception):
            raise result
        return result

    return load


class Data:
    """Lazily read inputs; each one is read and validated once."""

    def __init__(self, mode, exact, results, allow_partial, job_digest=None):
        self.mode = mode
        self.exact = exact
        self.results = results
        self.allow_partial = allow_partial
        self.errors = []
        self.notes = []
        self.cache = {}
        self.job_digest = job_digest

    def optional(self, loader, canvas, purpose):
        try:
            return loader()
        except Missing as reason:
            canvas.note(f"{purpose} omitted: {reason}")
        except Invalid:
            canvas.note(f"{purpose} omitted: invalid input, see errors")
        return None

    def exact_file(self, name):
        if self.exact is None:
            raise Missing(
                f"no exact-data directory given (--exact); {name} is written by {SOURCES[name]}"
            )
        path = self.exact / name
        if not path.is_file():
            raise Missing(f"{name} not found in {self.exact}; it is written by {SOURCES[name]}")
        return path

    def result_files(self, name):
        if self.results is None:
            raise Missing(
                f"no results directory given (--results); {name} is written by {SOURCES[name]}"
            )
        paths = [path for path in sorted(self.results.rglob(name)) if self.accepted(path.parent)]
        if not paths:
            raise Missing(
                f"no accepted {name} under {self.results}; it is written by {SOURCES[name]}"
            )
        return paths

    def job(self, path):
        return path.parent.relative_to(self.results).as_posix()

    def measurements(self, name, required):
        """Filter excluded backends before parsing any of their numeric fields."""
        for path in self.result_files(name):
            for row in read_table(path, required):
                if self.accepts_program(row, path):
                    yield (
                        self.job(path),
                        path,
                        {
                            **row,
                            "output": row.get("output") or "full",
                            "ranks": number(row, "ranks", path, int, 1),
                        },
                    )

    def check_site(self, folder):
        marker = folder / "measurement-site.json"
        if not marker.is_file():
            if self.mode == "server":
                raise Invalid(f"{folder}: Lomonosov-2 measurement-site.json is required")
            return
        try:
            site = json.loads(marker.read_text())
        except (OSError, ValueError) as error:
            raise Invalid(f"{marker}: unreadable measurement site: {error}") from error
        if not isinstance(site, dict):
            raise Invalid(f"{marker}: measurement site must be an object")
        if self.mode == "local":
            if site.get("site") != "local":
                raise Invalid(f"{folder}: this collection requires --mode server")
            return
        hostname = site.get("hostname", "")
        job = str(site.get("job_id", ""))
        if (
            site.get("site") != "lomonosov2"
            or not isinstance(hostname, str)
            or not re.fullmatch(r"n[0-9]+\.10p\.parallel\.ru", hostname)
            or not job.isdigit()
            or int(job) < 1
        ):
            raise Invalid(f"{marker}: expected Lomonosov-2 compute-node/job provenance")

    def accepts_program(self, row, path):
        backend = row["backend"]
        if self.mode == "local" and backend != "sequential":
            message = f"{path}: excluded {backend} rows; local measurements are sequential CPU only"
            if message not in self.notes:
                self.notes.append(message)
            return False
        if backend not in PROGRAMS:
            raise Invalid(f"{path}: unknown measured program {backend}")
        if backend != "cuda_mpi" and number(row, "ranks", path, int, 1) != 1:
            raise Invalid(f"{path}: {backend} runs as one process")
        return True

    def accepted(self, folder):
        self.check_site(folder)
        manifest = folder / "manifest.json"
        try:
            status = (
                json.loads(manifest.read_text()).get("status", "complete")
                if manifest.is_file()
                else "complete"
            )
        except ValueError:
            status = "unreadable"
        if status == "complete":
            return True
        message = f"{folder}: collection status is {status}"
        if self.allow_partial:
            if message not in self.notes:
                self.notes.append(message + "; included by --allow-partial")
            return True
        if message + "; use --allow-partial to include it" not in self.errors:
            self.errors.append(message + "; use --allow-partial to include it")
        return False

    @cached_input
    def structure(self):
        path = self.exact_file("article-structure.csv")
        rows = read_table(path, ["family", "scale_exponent", "layer", "accepted"])
        integers = [
            "scale_exponent",
            "layer",
            "accepted",
            "tier_width",
            "word_bound",
            "max_digits",
            "max_bits",
            "bits_bound",
        ]
        return [
            dict(row, **{key: number(row, key, path, int, 0) for key in integers if key in row})
            for row in rows
        ]

    @cached_input
    def graph(self):
        path = self.exact_file("information-graph.json")
        graph = json.loads(path.read_text())
        identifiers = {vertex["id"] for vertex in graph["vertices"]}
        if len(identifiers) != len(graph["vertices"]) or not identifiers:
            raise Invalid(f"{path}: vertex identifiers must be unique and present")
        if any(
            arc["source"] not in identifiers or arc["target"] not in identifiers
            for arc in graph["arcs"]
        ):
            raise Invalid(f"{path}: an arc refers to an unknown vertex")
        if any(
            type(vertex["layer"]) is not int or not vertex.get("kind")
            for vertex in graph["vertices"]
        ):
            raise Invalid(f"{path}: every vertex needs an integer layer and a kind")
        return graph

    @cached_input
    def memory(self):
        path = self.exact_file("memory.csv")
        return [
            {
                "radius": number(row, "radius", path, int, 0),
                "output": row.get("output") or "full",
                "device_live_bytes": number(
                    row, "device_live_bytes" if "device_live_bytes" in row else "device_bytes", path, int, 0
                ),
                "device_reserved_bytes": (
                    number(row, "device_reserved_bytes", path, int, 0)
                    if "device_reserved_bytes" in row else None
                ),
                "host_result_bytes": number(
                    row, "host_result_bytes" if "host_result_bytes" in row else "host_bytes", path, int, 0
                ),
                "device_limit_bytes": optional_number(row, "device_limit_bytes", path, int),
            }
            for row in read_table(path, ["radius"])
        ]

    @cached_input
    def cuda_memory(self):
        sizes = {}
        fields = [
            "case", "backend", "output", "ranks", "root", "radius", "words",
            "device_live_bytes", "device_reserved_bytes",
        ]
        configurations = {(row["job"], *configuration_key(row)): row for row in self.summary()}
        for job, path, row in self.measurements("cuda-memory.csv", fields):
            key = (job, *configuration_key(row))
            config = configurations.get(key)
            radius = number(row, "radius", path, int, 0)
            words = number(row, "words", path, int, 1)
            live = number(row, "device_live_bytes", path, int, 0)
            reserved = number(row, "device_reserved_bytes", path, int, live)
            if (
                row["backend"] != "cuda"
                or row["ranks"] != 1
                or row["output"] not in OUTPUTS
                or not row["root"]
                or key in sizes
                or config is None
                or (config["radius"], config.get("words")) != (radius, words)
            ):
                raise Invalid(f"{path}: memory rows must match distinct standalone CUDA configurations")
            sizes[key] = dict(root=row["root"], output=row["output"], radius=radius, words=words,
                              device_live_bytes=live, device_reserved_bytes=reserved)
        return sizes

    @cached_input
    def summary(self):
        """Every configuration of every collection."""

        required = [
            "case",
            "radius",
            "backend",
            "ranks",
            "block",
            "sample",
            "seconds",
            "entries",
        ]
        return summarize(self.measurements("samples.csv", required))

    def rows(self, weak=False):
        """One configuration per input; weak-scaling runs (study=weak) only on request."""
        return [row for row in self.unique_rows() if (row.get("study") == "weak") == weak]

    @cached_input
    def unique_rows(self):
        """A repeat in a later collection is reported, not pooled."""
        chosen, facts = {}, {}
        for row in self.summary():
            known = facts.setdefault(row["case"], (row["job"], case_view(row)))
            if known[1] != case_view(row):
                raise Invalid(
                    f"input {row['case']} differs between collections {known[0]} and {row['job']}"
                )
            key = configuration_key(row)
            if key in chosen:
                self.notes.append(
                    f"{row['case']}, {LABELS[key[1:3]]}, P = {row['ranks']}: "
                    f"repeated in {row['job']}; {chosen[key]['job']} is drawn"
                )
                continue
            chosen[key] = row
        return list(chosen.values())

    @cached_input
    def analytical(self):
        table = {}
        for _, path, row in self.measurements("analytical.csv", ["case", "backend", "ranks"]):
            key = configuration_key(row)
            if key in table:
                raise Invalid(f"{path}: repeated analytical row {key}")
            table[key] = {
                column: number(row, column, path)
                for column in [
                    "lower_seconds",
                    "upper_seconds",
                    "predicted_seconds",
                    "speedup_cap",
                ]
                if row.get(column) not in (None, "")
            }
        return table

    @cached_input
    def usage(self):
        """Resource traces keyed by (collection, input, program, output, P), then by rank."""

        runs = defaultdict(lambda: defaultdict(list))
        required = ["case", "backend", "ranks", "rank", "elapsed_seconds"]
        for job, path, row in self.measurements("usage.csv", required):
            key = (job, *configuration_key(row))
            rank = number(row, "rank", path, int, 0)
            if rank >= row["ranks"]:
                raise Invalid(f"{path}: rank {rank} of {row['ranks']} processes")
            runs[key][rank].append(
                dict(
                    elapsed_seconds=number(row, "elapsed_seconds", path, float, 0),
                    **{
                        field: (
                            None
                            if self.mode == "local"
                            and field not in ["cpu_busy_cores", "rss_mib"]
                            else optional_number(row, field, path)
                        )
                        for field in [
                            "cpu_busy_cores",
                            "gpu_busy_percent",
                            "rss_mib",
                            "device_memory_mib",
                            "network_sent_bytes_per_second",
                            "network_received_bytes_per_second",
                        ]
                    },
                )
            )
        for traces in runs.values():
            for points in traces.values():
                points.sort(key=lambda point: point["elapsed_seconds"])
        return runs

    @cached_input
    def process_times(self):
        times = defaultdict(lambda: defaultdict(list))
        required = ["case", "backend", "ranks", "rank", "seconds"]
        for job, path, row in self.measurements("process-times.csv", required):
            key = (job, *configuration_key(row))
            times[key][number(row, "rank", path, int, 0)].append(
                number(row, "seconds", path, float, 0)
            )
        return times

    @cached_input
    def digest(self):
        from job_digest import read_job_digest

        try:
            report = read_job_digest(self.job_digest)
        except (OSError, ValueError, KeyError) as error:
            raise Invalid(f"{self.job_digest}: {error}") from error
        jobs = {
            str(json.loads((path.parent / "measurement-site.json").read_text())["job_id"])
            for path in self.result_files("usage.csv")
        }
        if str(report["job_id"]) not in jobs:
            raise Invalid(f"{self.job_digest}: job {report['job_id']} is not among these collections")
        return report

    @cached_input
    def monitoring(self):
        if self.mode == "local":
            raise Missing("network monitoring belongs to Lomonosov-2 runs only")

        series = defaultdict(lambda: defaultdict(list))
        for path in self.result_files("monitoring.csv"):
            for row in read_table(path, ["node", "elapsed_seconds", "metric", "value"]):
                series[(self.job(path), row["metric"])][row["node"]].append(
                    (number(row, "elapsed_seconds", path, float, 0), number(row, "value", path))
                )
        return series


def case_view(row):
    return {
        key: row[key]
        for key in [
            "radius",
            "entries",
            "family",
            "scale",
            "seed",
            "walk_steps",
            "study",
            "words",
            "work",
            "candidates",
        ]
        if key in row
    }


class Canvas:
    def __init__(self, pyplot, output, identifier):
        self.pyplot = pyplot
        self.output = output
        self.identifier = identifier
        self.files = []
        self.notes = []

    def note(self, text):
        self.notes.append(text)

    def figure(self, columns=1, size=None, rows=1, sharex=False):
        if rows == 1 and columns > 2:
            count = columns
            rows = (count + 1) // 2
            figure = self.pyplot.figure(figsize=size or (8.2, 3.25 * rows), layout="constrained")
            grid = figure.add_gridspec(rows, 2)
            axes = [
                figure.add_subplot(grid[i // 2, :] if i == count - 1 and count % 2
                                   else grid[i // 2, i % 2])
                for i in range(count)
            ]
        else:
            figure, matrix = self.pyplot.subplots(
                rows, columns, figsize=size or (6.6 if columns == 1 else 8.2, 3.5 * rows),
                layout="constrained", squeeze=False, sharex=sharex,
            )
            axes = list(matrix.flat)
        for axis in axes:
            axis.grid(axis="y", alpha=0.8)
        return figure, axes

    def save(self, figure, suffix, footer, png_dpi=160, vector_pdf=False):
        from plot_style import finish_figure

        name = self.identifier.lower() + (
            "-" + re.sub(r"[^A-Za-z0-9_.-]+", "_", suffix) if suffix else ""
        )
        if footer:
            figure.supxlabel(fill(footer, width=int(figure.get_figwidth() * 13)),
                              fontsize=8, color="0.35")
        finish_figure(figure)
        figure.savefig(self.output / (name + ".svg"), metadata={"Date": None})
        figure.savefig(self.output / (name + ".png"), dpi=png_dpi)
        if vector_pdf:
            figure.savefig(
                self.output / (name + ".pdf"),
                dpi=600,
                metadata={"CreationDate": None, "ModDate": None},
            )
        self.pyplot.close(figure)
        self.files.append(name + ".svg")


def footer(data, kind, analytical=False):
    source = MODES[data.mode]["source"]
    text = {
        "exact": "",
        "measured": (
            f"Замеры ({source}): медианы блоков, отрезки \u2014 межквартильный размах блоков"
        ),
        "medians": f"Замеры ({source}): медианы блоков",
        "trace": f"Замеры ({source}): временные ряды одного запуска",
        "profile": f"Замеры ({source}): средние по времени загрузки и медианы времени процессов",
    }[kind]
    if analytical:
        text += "; штриховые линии и полосы \u2014 аналитические значения"
    return text


def errorbar(axis, xs, rows, field, scale=None, **style):
    divisor = scale or [1] * len(rows)
    centers = [row[field] / d for row, d in zip(rows, divisor)]
    low = [c - row[field + "_q1"] / d for c, row, d in zip(centers, rows, divisor)]
    high = [row[field + "_q3"] / d - c for c, row, d in zip(centers, rows, divisor)]
    return axis.errorbar(
        xs, centers, yerr=[low, high], marker=style.pop("marker", "o"), capsize=3, **style
    )


def legend(axis, columns=2):
    """Keep the key out of the plotting area and label each series once."""
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        axis.legend(unique.values(), unique.keys(), loc="lower center",
                    bbox_to_anchor=(0.5, 1.02), ncol=min(columns, len(unique)),
                    borderaxespad=0, fontsize=10)


def plain_log_ticks(axis, direction, low, high):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    coordinate = axis.xaxis if direction == "x" else axis.yaxis
    candidates = [m * 10.0**e for e in range(math.floor(math.log10(low)), math.ceil(math.log10(high))+1)
                  for m in (1, 2, 5)]
    ticks = [tick for tick in candidates if low <= tick <= high]
    if len(ticks) > 8:
        ticks = [tick for tick in ticks if math.isclose(math.log10(tick), round(math.log10(tick)))]
    coordinate.set_major_locator(FixedLocator(ticks))
    coordinate.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    coordinate.set_minor_formatter(NullFormatter())


def integer_axis(axis, values):
    from matplotlib.ticker import MaxNLocator

    values = sorted(set(values))
    if len(values) <= 16:
        axis.set_xticks(values)
    else:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))


def best_ranks(rows):
    """P with the least median time on the largest input; then held fixed."""
    if not rows:
        return None
    largest = max(rows, key=lambda row: (row["entries"], row["case"]))["case"]
    return min(
        (row for row in rows if row["case"] == largest),
        key=lambda row: (row["seconds"], row["ranks"]),
    )["ranks"]


def series_at_best(rows, backend, output, x):
    """One fixed P, measured at every x; best on the largest input among these P."""
    selected = [
        row for row in rows
        if row["backend"] == backend and row["output"] == output and x in row
    ]
    label = LABELS[(backend, output)]
    if backend == "cuda_mpi" and selected:
        ranks_at = defaultdict(set)
        for row in selected:
            ranks_at[row[x]].add(row["ranks"])
        common = set.intersection(*ranks_at.values())
        selected = [row for row in selected if row["ranks"] in common]
        if not selected:
            return [], label
        ranks = best_ranks(selected)
        selected = [row for row in selected if row["ranks"] == ranks]
        label += f", P = {ranks}"
    return selected, label


def grouped(rows, keys, *, sort=True):
    """Group once; preserve source order when it determines plot colors."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    if sort:
        return sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0]))
    return groups.items()


def group_name(keys, values):
    return ", ".join(
        f"{NAMES[key]} {NAMES.get(value, value)}"
        for key, value in zip(keys, values)
        if value is not None
    )


def group_file(values):
    return "-".join(str(value) for value in values if value is not None)


def largest_case(rows):
    return max(rows, key=lambda row: (row["entries"], row["case"]))["case"]


PLOTS = []


def plot(identifier, title):
    def register(function):
        PLOTS.append((identifier, title, function))
        return function

    return register


# The original graph layout is retained. Only vertex labels are replaced by markers.
INFORMATION_NODE_STYLES = {
    "input": ("s", "white", "Входные данные"),
    "state": ("h", "#dce7f0", "Состояние спуска"),
    "sigma": ("o", "#dce7f0", "Сумма координат"),
    "image": ("^", "#dce7f0", "Вычисление отражения"),
    "fixed": ("D", "#dce7f0", "Неподвижные метки"),
    "decreasing": ("v", "#f1dfbf", "Убывающая метка"),
    "special": ("*", "#e6dded", "Результат спуска"),
    "size": ("s", "#e6dded", "Размер слоя"),
    "prefix": ("P", "#e6dded", "Частичная сумма"),
    "storage": ("8", "#f1dfbf", "Буферы фронта"),
    "initialize": ("p", "#dcebdc", "Инициализация корня"),
    "parameters": ("d", "#dcebdc", "Параметры слоя"),
    "candidate": ("o", "#547f7b", "Новый кандидат"),
    "repeat": ("x", "#a34b40", "Неновый кандидат"),
    "output": ("^", "white", "Выходная запись"),
}


def information_node_type(vertex):
    kind = vertex["kind"]
    role = vertex["id"].split("-", 1)[0] if kind == "precompute" else kind
    if role not in INFORMATION_NODE_STYLES:
        raise Invalid(f"information graph: no marker for vertex type {role}")
    return role


@plot("W1", "Информационный граф")
def information_graph(data, canvas):
    from matplotlib.lines import Line2D

    graph = data.graph()
    colors = data.colors
    operations = sorted({arc["operation"] for arc in graph["arcs"]})
    roles = {vertex["id"]: information_node_type(vertex) for vertex in graph["vertices"]}
    detailed = any(vertex.get("phase") for vertex in graph["vertices"])
    phases = [
        ("descent", "Спуск", "#edf2f6"),
        ("layout", "Размеры слоёв, частичные суммы, память", "#f6f2e8"),
        ("expansion", "Послойное расширение", "#eef5ee"),
    ]
    phase_offset = {name: 1.5 * index for index, (name, _, _) in enumerate(phases)}
    drawing_row = {
        vertex["id"]: vertex["layer"] + phase_offset.get(vertex.get("phase"), 0)
        for vertex in graph["vertices"]
    }
    last_row = max(drawing_row.values())
    arithmetic = [
        operation for operation in operations if operation not in {"данные", "порядок", "параметры"}
    ]
    operation_colors = {
        operation: colors[index % len(colors)] for index, operation in enumerate(arithmetic)
    }
    operation_colors.update({"данные": "#75817a", "порядок": "#6e6295", "параметры": "#7fa6a3"})
    size = (16, max(5.5, 0.34 * (last_row + 2)) + 2.0) if detailed else (12, 7.5)
    figure, axes = canvas.figure(2, size=size)
    for axis, with_data in zip(axes, [False, True]):
        layers = defaultdict(list)
        for vertex in graph["vertices"]:
            if with_data or vertex["kind"] not in DATA_KINDS:
                layers[vertex["layer"]].append(vertex)
        width = max(len(members) for members in layers.values())
        position = {}
        for members in layers.values():
            spaced = detailed and all(vertex.get("phase") != "expansion" for vertex in members)
            ordinary = [
                vertex
                for vertex in members
                if not (vertex.get("phase") == "expansion" and vertex.get("label"))
            ]
            spacing = max(1, width / (len(ordinary) + 1)) if spaced else 1
            for index, vertex in enumerate(ordinary):
                position[vertex["id"]] = (
                    (index - (len(ordinary) - 1) / 2) * spacing,
                    -drawing_row[vertex["id"]],
                )
            for vertex in members:
                if vertex.get("phase") == "expansion" and vertex.get("label"):
                    position[vertex["id"]] = (-width / 2 - 9, -drawing_row[vertex["id"]])
        if detailed:
            for phase, label, color in phases:
                rows = [
                    drawing_row[vertex["id"]]
                    for members in layers.values()
                    for vertex in members
                    if vertex.get("phase") == phase
                ]
                if rows:
                    axis.axhspan(-max(rows) - 0.45, -min(rows) + 1.8, color=color, zorder=0)
                    axis.text(
                        0.015,
                        -min(rows) + 1.4,
                        label,
                        transform=axis.get_yaxis_transform(),
                        va="top",
                        fontsize=17,
                        fontweight="bold",
                    )
        for arc in graph["arcs"]:
            if arc["source"] in position and arc["target"] in position:
                parameter = arc["operation"] == "параметры"
                axis.annotate(
                    "",
                    xy=position[arc["target"]],
                    xytext=position[arc["source"]],
                    arrowprops={
                        "arrowstyle": "-|>",
                        "lw": 0.5 if parameter else 0.9,
                        "alpha": 0.3 if parameter else 0.75,
                        "linestyle": "--" if arc["operation"] == "порядок" else "-",
                        "shrinkA": 7 if detailed else 5,
                        "shrinkB": 7 if detailed else 5,
                        "color": operation_colors[arc["operation"]],
                    },
                )
        for role, (marker, fill, _) in INFORMATION_NODE_STYLES.items():
            points = [
                position[vertex["id"]]
                for members in layers.values()
                for vertex in members
                if roles[vertex["id"]] == role
            ]
            if points:
                small = role in {"candidate", "repeat", "output"}
                appearance = (
                    {"color": fill} if marker == "x" else {"facecolor": fill, "edgecolor": "0.2"}
                )
                axis.scatter(
                    *zip(*points),
                    marker=marker,
                    s=36 if small else 180,
                    zorder=3,
                    linewidth=1,
                    **appearance,
                )
        axis.set_axis_off()
        axis.set_title(
            "С входными и выходными данными" if with_data else "Без входных и выходных данных",
            fontsize=18,
        )
        if detailed:
            axis.set_ylim(-last_row - 1, 2)
            axis.margins(x=0.08)
    handles = [
        Line2D(
            [],
            [],
            color=operation_colors[operation],
            linestyle="--" if operation == "порядок" else "-",
            label=operation,
        )
        for operation in operations
    ]
    present = set(roles.values())
    handles += [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="none",
            color=fill if marker == "x" else "0.2",
            markerfacecolor=fill,
            markersize=10,
            label=label,
        )
        for role, (marker, fill, label) in INFORMATION_NODE_STYLES.items()
        if role in present
    ]
    figure.legend(
        handles=handles,
        loc="outside upper center",
        ncols=3,
        fontsize=18,
        handlelength=1.5,
        columnspacing=1.2,
        labelspacing=0.45,
        title=rf"$b^0={graph['root']}$, $d={graph['radius']}$",
        title_fontsize=18,
    )
    canvas.save(figure, "", "", png_dpi=300, vector_pdf=True)


def root_label(rows, family):
    return next(
        (row["root"] for row in rows if row["family"] == family and row.get("root")), family
    )


@plot("W2", "Ресурс параллелизма по слоям")
def parallelism_resource(data, canvas):
    rows = data.structure()
    figure, (axis,) = canvas.figure(1)
    bounds, roots = {}, {}
    for index, ((family,), family_rows) in enumerate(grouped(rows, ["family"], sort=False)):
        exponent = min(row["scale_exponent"] for row in family_rows)
        series = sorted(
            (row for row in family_rows if row["scale_exponent"] == exponent),
            key=lambda row: row["layer"],
        )
        roots[family] = root_label(family_rows, family)
        layers = [row["layer"] for row in series]
        (line,) = axis.plot(
            layers,
            [row["accepted"] for row in series],
            marker=MARKERS[index % len(MARKERS)],
            label=roots[family],
        )
        if "tier_width" in series[0]:
            axis.plot(
                layers,
                [row["tier_width"] for row in series],
                linestyle="--",
                color=line.get_color(),
                label=roots[family] + ", ширина яруса",
            )
        if "word_bound" in series[0]:
            bounds[family] = (layers, [row["word_bound"] for row in series])
    if len({json.dumps(bound) for bound in bounds.values()}) == 1:
        axis.plot(
            *next(iter(bounds.values())), color="0.45", linestyle=":", label="Граница числа слов"
        )
    else:
        for family, bound in bounds.items():
            axis.plot(
                *bound, color="0.45", linestyle=":", label="Граница числа слов, " + roots[family]
            )
    if "root" not in rows[0]:
        canvas.note("root column absent: family names label the roots")
    if "tier_width" not in rows[0]:
        canvas.note("tier_width column absent: layer sizes only")
    if not bounds:
        canvas.note("word_bound column absent: no bound line")
    axis.set_yscale("symlog", linthresh=1)
    axis.set(xlabel=r"Слой $\ell$", ylabel=r"Вершин в слое $|L_\ell|$")
    integer_axis(axis, [row["layer"] for row in rows])
    legend(axis)
    canvas.save(figure, "", footer(data, "exact"))


@plot("W3", "Длина координат по слоям")
def coordinate_width(data, canvas):
    rows = data.structure()
    column = next((name for name in ["max_bits", "max_digits"] if name in rows[0]), None)
    if column is None:
        raise Missing("article-structure.csv has neither max_bits nor max_digits")
    if "root" not in rows[0]:
        canvas.note("root column absent: family names label the roots")
    if column == "max_digits":
        canvas.note("max_bits column absent: decimal digits drawn")
    lines, constant = [], []
    for index, ((family,), family_rows) in enumerate(grouped(rows, ["family"], sort=False)):
        scales = grouped(family_rows, ["scale_exponent"], sort=False)
        root = root_label(family_rows, family)
        for style, ((exponent,), scale_rows) in zip(["-", "--", ":", "-."], sorted(scales)):
            series = sorted(scale_rows, key=lambda row: row["layer"])
            label = root + (rf" $\times 10^{{{exponent}}}$" if exponent else "")
            if len({row[column] for row in series}) == 1:
                constant.append(f"{label}: {series[0][column]}")
            else:
                lines.append((index, style, label, series))
    if not lines:
        raise Missing(
            "every coordinate width in article-structure.csv is constant: " + "; ".join(constant)
        )
    if constant:
        canvas.note("constant widths not drawn: " + "; ".join(constant))
    if "bits_bound" not in rows[0]:
        canvas.note("bits_bound column absent: no bound line")
    figure, (axis,) = canvas.figure(1, size=(9.5, 4.6))
    for index, style, label, series in lines:
        layers = [row["layer"] for row in series]
        (line,) = axis.plot(
            layers,
            [row[column] for row in series],
            linestyle=style,
            label=label,
            color=data.colors[index % len(data.colors)],
            marker=MARKERS[index % len(MARKERS)],
        )
        if "bits_bound" in series[0]:
            axis.plot(
                layers,
                [row["bits_bound"] for row in series],
                color=line.get_color(),
                linestyle=":",
                linewidth=1,
                label=label + ", верхняя граница",
            )
    axis.set(
        xlabel=r"Слой $\ell$",
        ylim=(0, None),
        ylabel="Битов в наибольшей координате"
        if column == "max_bits"
        else "Десятичных цифр в наибольшей координате",
    )
    integer_axis(axis, [row["layer"] for row in rows])
    # Two lines per input and scale: the legend goes beside the axes, not over the lines.
    axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    canvas.save(figure, "", footer(data, "exact"))


def no_pairs(axis):
    axis.text(
        0.5,
        0.5,
        "Нет парных замеров\nпоследовательной программы",
        ha="center",
        va="center",
        transform=axis.transAxes,
    )


@plot("W4", "Сильная масштабируемость")
def strong_scaling(data, canvas):
    rows = data.rows()
    cases = [(case, series) for (case,), series in grouped(
        [row for row in rows if row["backend"] == "cuda_mpi"], ["case"]
    ) if len({row["ranks"] for row in series}) >= 2]
    if not cases:
        raise Missing("no input measured by MPI + CUDA at two or more P")
    for case, case_rows in cases:
        figure, axes = canvas.figure(2, size=(8.4, 3.5))
        for index, output in enumerate(OUTPUTS):
            series = sorted((row for row in case_rows if row["output"] == output),
                            key=lambda row: row["ranks"])
            if not series:
                continue
            ranks = [row["ranks"] for row in series]
            color, marker = data.colors[index], MARKERS[index]
            errorbar(axes[0], ranks, series, "seconds", scale=[0.001] * len(series),
                     color=color, marker=marker, markevery=max(1, len(series) // 10),
                     label=NAMES[output])
            reference = next((row for row in series if row["ranks"] == 1), None)
            ratios = []
            if reference:
                for row in series:
                    common = row["block_medians"].keys() & reference["block_medians"].keys()
                    if common:
                        val, lo, hi = spread([reference["block_medians"][b] / row["block_medians"][b]
                                              for b in sorted(common)])
                        ratios.append(dict(row, relative=val, relative_q1=lo, relative_q3=hi))
            if ratios:
                errorbar(axes[1], [row["ranks"] for row in ratios], ratios, "relative",
                         color=color, marker=marker, markevery=max(1, len(ratios) // 10))
        ranks = sorted({row["ranks"] for row in case_rows})
        axes[0].set(yscale="log", ylabel="Время построения, мс")
        axes[1].set(ylabel=r"Ускорение $T_1/T_p$")
        if axes[1].has_data():
            axes[1].plot(ranks, ranks, color="#75695e", linestyle="--", label="Предел")
            legend(axes[1])
        else:
            no_pairs(axes[1])
            canvas.note(f"{case}: no common one-process reference")
        legend(axes[0])
        for axis in axes:
            integer_axis(axis, ranks)
            axis.set_xlabel("Число процессов")
        plain_log_ticks(axes[0], "y", *axes[0].get_ylim())
        figure.suptitle(f"MPI + CUDA, радиус {case_rows[0]['radius']}")
        canvas.save(figure, case, footer(data, "measured"))


@plot("W5", "Производительность и эффективность по числу узлов и радиусу")
def performance_surface(data, canvas):
    import numpy
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    keys = ROOT_KEYS + ["scale"]
    drawn = False
    for values, family in grouped([row for row in data.rows() if row["backend"] == "cuda_mpi"], keys):
        ranks = sorted({row["ranks"] for row in family})
        radii = sorted({row["radius"] for row in family})
        if min(len(ranks), len(radii)) < 2:
            continue
        count = "candidates" if all("candidates" in row for row in family) else "entries"
        metrics = (
            (lambda row: row[count] / (1e6 * row["seconds"]),
             "Млн кандидатов/с" if count == "candidates" else "Млн вершин/с"),
            (lambda row: 100 * row["speedup"] / row["ranks"]
             if row["speedup"] is not None else numpy.nan, "Эффективность, %"),
        )
        cmap = LinearSegmentedColormap.from_list(
            "descartes", ["#faf5ee", "#d39978", "#743a27"]
        ).with_extremes(bad="#dedad5")
        for output in OUTPUTS:
            series = [row for row in family if row["output"] == output]
            if not series:
                continue
            figure, axes = canvas.figure(2, size=(8.6, 3.0))
            for axis, (metric, label) in zip(axes, metrics):
                points = {(r["radius"], r["ranks"]): metric(r) for r in series}
                all_measured = [metric(row) for row in family if numpy.isfinite(metric(row))]
                norm = Normalize(vmin=0, vmax=max(all_measured, default=1))
                matrix = [[points.get((d,p), numpy.nan) for p in ranks] for d in radii]
                # Integer cell boundaries keep unmeasured cells visible without
                # interpolation and export as rectangles rather than raster tiles.
                image = axis.pcolormesh(
                    numpy.arange(len(ranks) + 1) - 0.5,
                    numpy.arange(len(radii) + 1) - 0.5,
                    numpy.ma.masked_invalid(matrix), norm=norm, cmap=cmap,
                    shading="flat",
                )
                colorbar = figure.colorbar(image, ax=axis, label=label, fraction=0.065, pad=0.04)
                colorbar.solids.set_rasterized(False)
                ticks = numpy.linspace(0, len(ranks) - 1, min(len(ranks), 6)).round().astype(int)
                axis.set_xticks(ticks, [ranks[i] for i in ticks])
                axis.set_yticks(range(len(radii)), radii)
                axis.set(xlabel="Процессы", ylabel="Радиус")
                axis.grid(False)
            if len(series) < len(radii) * len(ranks):
                canvas.note(f"{group_name(keys, values)}, {output}: incomplete (P, d) grid: measured cells only")
            figure.suptitle("MPI + CUDA · " + NAMES[output])
            canvas.save(figure, group_file((*values, output)), "Серый цвет — нет замера или опорного времени CPU")
            drawn = True
    if not drawn:
        raise Missing("no MPI + CUDA runs over two or more P and two or more radii")


@plot("W6", "Слабая масштабируемость")
def weak_scaling(data, canvas):
    keys = ROOT_KEYS + ["scale"]
    rows = [row for row in data.rows(weak=True) if row["backend"] == "cuda_mpi"]
    drawn = False
    for values, family in grouped(rows, keys):
        upper = max(row["seconds_q3"] for row in family) * 1.12 * 1e3
        for output in OUTPUTS:
            series = sorted((row for row in family if row["output"] == output),
                            key=lambda row: row["ranks"])
            ranks = [row["ranks"] for row in series]
            if len(set(ranks)) != len(ranks) or len(ranks) < 2:
                continue
            figure, (axis,) = canvas.figure(1, size=(6.55, 3.2))
            positions = range(len(series))
            errorbar(axis, positions, series, "seconds", scale=[0.001] * len(series),
                     color=data.colors[OUTPUTS.index(output)])
            axis.axhline(1000 * series[0]["seconds"], color="#75695e", linestyle="--",
                         label="Время одного процесса")
            axis.set_xticks(positions, [f"{r['ranks']} / {r['radius']}" for r in series])
            axis.set(xlabel="Число процессов / радиус", ylabel="Время построения, мс",
                     ylim=(0, upper))
            legend(axis)
            figure.suptitle("MPI + CUDA · " + NAMES[output])
            canvas.save(figure, group_file((*values, output)), footer(data, "measured"))
            drawn = True
    if not drawn:
        raise Missing("no weak series with at least two distinct process counts")


@plot("W7", "Динамические характеристики запуска")
def monitoring(data, canvas):
    runs = data.usage()
    key = max(
        runs,
        key=lambda key: (
            key[2] == "cuda_mpi",
            any(
                point["network_sent_bytes_per_second"] is not None
                for points in runs[key].values()
                for point in points
            ),
            key[4],
            key[1],
        ),
    )
    if key[2] != "cuda_mpi":
        canvas.note(f"no MPI + CUDA trace: {LABELS[key[2:4]]} drawn")
    traces = runs[key]
    fields = [
        ("cpu_busy_cores", "Занятых ядер CPU", 1),
        ("gpu_busy_percent", "Загрузка GPU, %", 1),
    ]
    if data.mode == "server":
        fields += [
            ("network_sent_bytes_per_second", "Передача IB, МиБ/с", 1024**2),
            ("network_received_bytes_per_second", "Приём IB, МиБ/с", 1024**2),
        ]
    panels = [
        (field, label, scale)
        for field, label, scale in fields
        if any(point[field] is not None for points in traces.values() for point in points)
    ]
    port_trace = any(field.startswith("network_") for field, _, _ in panels)
    if port_trace:
        missing = [
            rank
            for rank in range(key[4])
            if sum(
                point["network_sent_bytes_per_second"] is not None
                and point["network_received_bytes_per_second"] is not None
                for point in traces.get(rank, [])
            ) < 2
        ]
        if missing:
            canvas.note(f"fewer than two InfiniBand counter samples on ranks {missing}")
    metrics = {}
    digest = data.optional(data.digest, canvas, "job monitoring") if data.job_digest is not None else None
    if data.mode == "server" and not port_trace and digest is not None:
        canvas.note("Job Digest monitoring is job-wide and aggregated; per-node traffic of the selected invocation is unavailable")
    elif data.mode == "server" and not port_trace:
        table = data.optional(data.monitoring, canvas, "network traffic (no InfiniBand counter series in usage.csv)")
        metrics = {
            metric: nodes for (job, metric), nodes in sorted((table or {}).items()) if job == key[0]
        }
        if table is not None and not metrics:
            canvas.note(f"monitoring.csv has no series for collection {key[0]}")
    elif data.mode == "local":
        canvas.note("local mode: Infiniband traffic is recorded only on the server")
    if not panels and not metrics:
        raise Missing(f"the selected trace {key} has no CPU or GPU load")
    figure, axes = canvas.figure(
        1,
        size=(7.1, 2.05 * (len(panels) + len(metrics))),
        rows=len(panels) + len(metrics),
        sharex=True,
    )
    # Per-rank times have separate origins, so do not aggregate a pointwise envelope.
    focus_rank = min(traces)
    for axis, (field, label, scale) in zip(axes, panels):
        ranked = [(rank, [pt for pt in pts if pt[field] is not None])
                  for rank, pts in sorted(traces.items())]
        ranked = [(rank, pts) for rank,pts in ranked if pts]
        first = next((rank for rank, _ in ranked if rank == focus_rank), ranked[0][0])
        last = max(ranked, key=lambda entry: entry[1][-1]["elapsed_seconds"])[0]
        for i, rank in enumerate(dict.fromkeys((first, last))):
            points = dict(ranked)[rank]
            axis.plot([pt["elapsed_seconds"] for pt in points],
                      [pt[field] / scale for pt in points], color=data.colors[i],
                      label=f"Процесс {rank}", marker=MARKERS[i], markevery=max(1,len(points)//7))
        axis.set(ylabel=label, ylim=(0, None))
        legend(axis)
    for axis, (metric, nodes) in zip(axes[len(panels) :], metrics.items()):
        node = min(nodes)
        axis.plot(*zip(*sorted(nodes[node])), label=node)
        axis.set(ylabel=metric)
        legend(axis)
    axes[-1].set_xlabel("Секунд от начала")
    title = "weak" if key[1].startswith("weak-") else key[1]
    figure.suptitle(f"{title}, {LABELS[key[2:4]]}, P = {key[4]}")
    note = "; трафик доступных портов InfiniBand узла, включая посторонние процессы" if port_trace else ""
    canvas.save(figure, "", footer(data, "trace") + note)
    if digest is not None:
        overview = Canvas(canvas.pyplot, canvas.output, "job-monitoring")
        job_monitoring(digest, overview)
        canvas.files.extend(overview.files)


def job_monitoring(report, canvas):
    fields = [
        ("cpu_user", "Загрузка CPU, %", 1),
        ("gpu_load", "Загрузка GPU, %", 1),
        ("ib_rcv_data_mpi", "IB: приём, МиБ", 1024**2),
        ("ib_xmit_data_mpi", "IB: передача, МиБ", 1024**2),
    ]
    available = [(name, label, scale) for name, label, scale in fields if name in report["metrics"]]
    figure, axes = canvas.figure(1, rows=len(available), size=(10, 2.5 * len(available)), sharex=True)
    for axis, (name, label, scale) in zip(axes, available):
        points = report["metrics"][name]
        minutes = [point["elapsed_seconds"] / 60 for point in points]
        series = {
            statistic: [math.nan if point[statistic] is None else point[statistic] / scale for point in points]
            for statistic in ("min", "max", "avg")
        }
        axis.fill_between(minutes, series["min"], series["max"], alpha=0.18, label="Минимум \u2014 максимум")
        axis.plot(minutes, series["avg"], label="Среднее")
        axis.set(ylabel=label, ylim=(0, None))
        legend(axis)
    axes[-1].set_xlabel("Минут от начала задания")
    figure.suptitle(f"Задание {report['job_id']}: сводный мониторинг {report['nodes']} узлов")
    canvas.save(figure, str(report['job_id']), "Job Digest: агрегированные данные всего задания; сетевые единицы сохранены по подписи источника")


def measured_series(rows, x, canvas):
    """Two or more values of x; MPI + CUDA at one commonly measured P."""
    result = []
    for backend, output in VARIANTS:
        series, label = series_at_best(rows, backend, output, x)
        chosen = {}
        for row in sorted(
            (row for row in series if x in row), key=lambda row: (row[x], row["case"])
        ):
            if row[x] in chosen:
                canvas.note(
                    f"{label}: {chosen[row[x]]['case']} and {row['case']} "
                    f"share {x} = {row[x]}; {chosen[row[x]]['case']} is drawn"
                )
            else:
                chosen[row[x]] = row
        if len(chosen) >= 2:
            result.append((backend, output, label, list(chosen.values())))
    return result


def predictions_for(rows, table, field):
    for row in rows:
        prediction = table.get(configuration_key(row), {}).get(field)
        if prediction is not None:
            yield row, prediction


def predicted_lines(axis, table, series, x, color):
    points = [(row[x], value) for row, value in predictions_for(series, table, "predicted_seconds")]
    if len(points) >= 2:
        axis.plot(*zip(*points), linestyle="--", color=color, linewidth=1)
        return True
    return False


def time_plot(data, canvas, series, x, table):
    """The shared time/size and time/coordinate-width comparison."""
    figure, (axis,) = canvas.figure(1, size=(6.65, 4.0))
    analytical = False
    for _, _, label, rows in series:
        color = errorbar(axis, [row[x] for row in rows], rows, "seconds", label=label)[
            0
        ].get_color()
        analytical |= predicted_lines(axis, table, rows, x, color)
    axis.set(xscale="log", yscale="log", ylabel="Время построения, с")
    legend(axis)
    return figure, axis, analytical


@plot("R2", "Время в зависимости от работы")
def time_against_work(data, canvas):
    rows = data.rows()
    x = "work" if all("work" in row for row in rows) else "entries"
    series = measured_series(rows, x, canvas)
    if not series:
        raise Missing("no program measured at two or more input sizes")
    if x == "entries":
        canvas.note("work column absent: the axis counts ball vertices")
    table = data.optional(data.analytical, canvas, "analytical predictions") or {}
    figure, axis, analytical = time_plot(data, canvas, series, x, table)
    axis.set_xlabel("Работа построения шара" if x == "work" else "Вершин в шаре")
    canvas.save(figure, "", footer(data, "measured", analytical) + BEST)


@plot("R3", "Ускорение в зависимости от радиуса")
def speedup_against_radius(data, canvas):
    keys = ROOT_KEYS + ["scale"]
    drawn = False
    table = None
    for values, rows in grouped([row for row in data.rows() if row["speedup"] is not None], keys):
        series = [
            item for item in measured_series(rows, "radius", canvas) if item[0] != "sequential"
        ]
        if not series:
            continue
        if table is None:
            table = data.optional(data.analytical, canvas, "analytical speedup caps") or {}
        figure, (axis,) = canvas.figure(1, size=(6.65, 4.0))
        bounds = []
        radii = sorted({row["radius"] for _, _, _, subset in series for row in subset})
        for i, (_, _, label, subset) in enumerate(series):
            color, marker = data.colors[i % len(data.colors)], MARKERS[i % len(MARKERS)]
            errorbar(axis, [row["radius"] for row in subset], subset, "speedup",
                     label=label, color=color, marker=marker)
            caps = [(row["radius"], cap)
                    for row, cap in predictions_for(subset, table, "speedup_cap")]
            if len(caps) >= 2:
                bounds.append((label, color, marker, caps))
        axis.axhline(1, color="0.5", linestyle=":", label="Время CPU")
        axis.set(xlabel="Радиус", ylabel=r"Ускорение $T_{seq}/T$", yscale="log")
        plain_log_ticks(axis, "y", *axis.get_ylim())
        integer_axis(axis, radii)
        legend(axis)
        canvas.save(figure, group_file(values), footer(data, "measured") + BEST)
        if bounds:
            figure, (axis,) = canvas.figure(1, size=(6.65, 3.2))
            for label, color, marker, caps in bounds:
                axis.plot(*zip(*caps), color=color, marker=marker, linestyle="--", label=label)
            axis.set(xlabel="Радиус", ylabel="Условная верхняя граница", yscale="log")
            plain_log_ticks(axis, "y", *axis.get_ylim())
            integer_axis(axis, radii)
            legend(axis)
            canvas.save(figure, group_file(values) + "-bound", "Расчётная граница ускорения")
        drawn = True
    if not drawn:
        raise Missing("no parallel program with paired speedups at two or more radii")


@plot("R4", "Три программы на одном входе")
def variants_on_one_input(data, canvas):
    rows = data.rows()
    cases = [row for row in rows if row["backend"] != "sequential" and row["speedup"] is not None]
    if not cases:
        raise Missing("no input with a sequential run and a paired parallel run")
    case = largest_case(cases)
    entries = []
    for backend, output in VARIANTS:
        series, label = series_at_best(
            [row for row in rows if row["case"] == case], backend, output, "case"
        )
        entries.extend((label, row) for row in series)
    figure, (axis,) = canvas.figure(1, size=(6.65, 3.2))
    names = []
    for i, (label, row) in enumerate(entries):
        center, low, high = (row["seconds"] * 1000, row["seconds_q1"] * 1000,
                             row["seconds_q3"] * 1000)
        axis.errorbar(center, i, xerr=[[center-low], [high-center]], capsize=3,
                      fmt=MARKERS[i % len(MARKERS)], color=data.colors[i % len(data.colors)])
        names.append(label.replace(", одна координата", " · координаты"))
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set(xscale="log", xlabel="Время построения, мс")
    plain_log_ticks(axis, "x", *axis.get_xlim())
    axis.grid(axis="x", alpha=0.8)
    figure.suptitle(f"Радиус {entries[0][1]['radius']}")
    canvas.save(figure, case, footer(data, "measured"))


@plot("R5", "Расчётное и измеренное время")
def predicted_against_measured(data, canvas):
    table = data.analytical()
    rows = data.rows()
    points = defaultdict(list)
    for row, prediction in predictions_for(rows, table, "predicted_seconds"):
        points[LABELS[(row["backend"], row["output"])]].append((prediction, row))
    if not points:
        raise Missing("analytical.csv has no predicted_seconds for a measured configuration")
    figure, (axis,) = canvas.figure(1, size=(6, 5.4))
    for label, values in points.items():
        errorbar(
            axis,
            [prediction for prediction, _ in values],
            [row for _, row in values],
            "seconds",
            label=label,
            linestyle="none",
        )
    limits = [min(min(p, r["seconds_q1"]) for p, r in values) for values in points.values()]
    limits += [max(max(p, r["seconds_q3"]) for p, r in values) for values in points.values()]
    axis.plot(
        [min(limits), max(limits)],
        [min(limits), max(limits)],
        color="0.5",
        linestyle=":",
        label="Совпадение",
    )
    axis.set(xscale="log", yscale="log", xlabel="Расчётное время, с", ylabel="Измеренное время, с")
    axis.set(xlim=(min(limits) / 1.25, max(limits) * 1.25),
             ylim=(min(limits) / 1.25, max(limits) * 1.25), aspect="equal")
    legend(axis)
    canvas.save(figure, "", footer(data, "measured"))

    rank_series = [row for row in rows if row.get("study") == "strong"
                   and row["backend"] == "cuda_mpi"]
    if rank_series:
        case = largest_case(rank_series)
        draw_prediction_residuals([row for row in rank_series if row["case"] == case],
                                  table, data, canvas)


def draw_prediction_residuals(rows, table, data, canvas):
    from matplotlib.colors import LinearSegmentedColormap
    from numpy import ma

    residuals = {
        (row["output"], row["ranks"]): math.log2(row["seconds"] / prediction)
        for row, prediction in predictions_for(rows, table, "predicted_seconds")
        if row["seconds"] > 0 and prediction > 0
    }
    if not residuals:
        return
    first, last = min(row["ranks"] for row in rows), max(row["ranks"] for row in rows)
    ranks = range(first, last + 1)
    values = ma.masked_all((len(OUTPUTS), len(ranks)))
    for i, output in enumerate(OUTPUTS):
        for j, rank in enumerate(ranks):
            if (output, rank) in residuals:
                values[i, j] = residuals[output, rank]

    limit = max(1, math.ceil(max(map(abs, residuals.values()))))
    colors = LinearSegmentedColormap.from_list(
        "residuals", (data.colors[1], "#fbfaf6", data.colors[0])
    )
    colors.set_bad("#aeb6bf")
    figure, (axis,) = canvas.figure(1, size=(7.1, 2.45))
    axis.grid(False)
    grid = axis.pcolormesh(
        [rank - 0.5 for rank in range(first, last + 2)],
        range(len(OUTPUTS) + 1), values, cmap=colors,
        vmin=-limit, vmax=limit, shading="flat",
        edgecolors="#ffffff", linewidth=0.25,
    )
    axis.set_yticks([i + 0.5 for i in range(len(OUTPUTS))], [NAMES[o] for o in OUTPUTS])
    axis.invert_yaxis()
    step = max(1, math.ceil((last - first) / 10))
    axis.set_xticks(sorted({first, last, *range(step, last, step)} & set(ranks)))
    axis.set(xlabel="Процессы", title=f"MPI + CUDA · радиус {rows[0]['radius']}")
    scale = figure.colorbar(grid, ax=axis, pad=0.025, aspect=9,
                            ticks=range(-limit, limit + 1))
    scale.set_ticklabels([f"{2.0**value:g}×".replace(".", ",")
                          for value in range(-limit, limit + 1)])
    scale.solids.set_rasterized(False)
    caption = "Цвет показывает отношение измерения к прогнозу"
    if ma.is_masked(values):
        caption += " · серым отмечены пропуски"
    canvas.save(figure, "residuals", caption)


@plot("R6", "Составляющие времени")
def time_breakdown(data, canvas):
    rows = [row for row in data.rows() if row["backend"] == "cuda_mpi"
            and any(column in row for column, _ in PHASES)]
    if not rows:
        raise Missing("samples.csv has no MPI phase measurements")
    case = largest_case(rows)
    rows = [row for row in rows if row["case"] == case]
    ranks = sorted({row["ranks"] for row in rows})
    selected = {ranks[0], ranks[-1]} | ({8, 27} & set(ranks))
    if len(selected) == 2 and len(ranks) > 3:
        selected.add(ranks[len(ranks)//2])
    figure, axes = canvas.figure(2, size=(8.3, 3.8))
    shared_max = 0.0
    handles, labels = [], []
    for axis, output in zip(axes, OUTPUTS):
        series = sorted((row for row in rows if row["output"] == output and row["ranks"] in selected),
                        key=lambda row: row["ranks"])
        if not series:
            axis.set_visible(False)
            continue
        positions = list(range(len(series)))
        bottom = [0.0] * len(series)
        for i, (field, label) in enumerate(PHASES):
            heights = [1000 * row.get(field, 0) for row in series]
            if any(heights):
                bars = axis.bar(positions, heights, bottom=bottom, label=label,
                                color=data.colors[i], width=0.67)
                if label not in labels:
                    handles.append(bars)
                    labels.append(label)
                bottom = [b + h for b,h in zip(bottom,heights)]
        axis.set_xticks(positions, [row["ranks"] for row in series])
        axis.set(title=NAMES[output], xlabel="Процессы", ylabel="Время фаз, мс")
        shared_max = max([shared_max, *bottom])
    for axis in axes:
        axis.set_ylim(0, 1.06 * shared_max)
    if handles:
        figure.legend(handles, labels, loc="outside upper center", ncols=2)
    canvas.save(figure, case, "Составляющие на самом медленном процессе; медианы фаз считаются отдельно")


@plot("R7", "Загрузка ресурсов и время процессов")
def utilization(data, canvas):
    usage = data.optional(data.usage, canvas, "utilization")
    times = data.optional(data.process_times, canvas, "per-process time")
    if usage is None and times is None:
        raise Missing("; ".join(canvas.notes))
    panels = []
    selected = None
    if usage:
        runs = defaultdict(dict)
        for key, traces in usage.items():
            if key[2] == "cuda_mpi":
                means = {
                    field: [weighted_mean(points, field) for points in traces.values()]
                    for field in ["cpu_busy_cores", "gpu_busy_percent"]
                }
                runs[key[1:4]].setdefault(
                    key[4],
                    {
                        field: statistics.mean(values)
                        for field, values in means.items()
                        if values and None not in values
                    },
                )
        if runs:
            selected = max(runs, key=lambda key: (len(runs[key]), key))
            for field, label in [
                ("cpu_busy_cores", "Занятых ядер CPU на процесс"),
                ("gpu_busy_percent", "Средняя загрузка GPU, %"),
            ]:
                points = sorted(
                    (p, values[field]) for p, values in runs[selected].items() if field in values
                )
                if points:
                    panels.append(("usage", label, points, selected))
        else:
            canvas.note("usage.csv has no MPI + CUDA trace")
    if times:
        key = max(
            (key for key in times if key[2] == "cuda_mpi"),
            key=lambda key: (key[1:4] == selected, key[4], key[1]),
            default=None,
        )
        if key:
            panels.append(
                (
                    "times",
                    "Медиана времени процесса, с",
                    sorted(
                        (rank, statistics.median(values)) for rank, values in times[key].items()
                    ),
                    key,
                )
            )
        else:
            canvas.note("process-times.csv has no MPI + CUDA run")
    if not panels:
        raise Missing("; ".join(canvas.notes))
    figure, axes = canvas.figure(len(panels))
    for axis, (kind, label, points, key) in zip(axes, panels):
        if kind == "usage":
            axis.plot(*zip(*points), marker="o")
            axis.set(
                xlabel=MODES[data.mode]["ranks"],
                ylabel=label,
                ylim=(0, None),
                title=f"{key[0]}, {LABELS[key[1:3]]}",
            )
            integer_axis(axis, [p for p, _ in points])
        else:
            axis.bar(*zip(*points), color=data.colors[1])
            integer_axis(axis, [rank for rank, _ in points])
            axis.set(
                xlabel="Номер процесса",
                ylabel=label,
                title=f"{key[1]}, {LABELS[key[2:4]]}, P = {key[4]}",
            )
    canvas.save(figure, "", footer(data, "profile"))


def memory_axes(axis, radii):
    axis.set(yscale="log", xlabel="Радиус d", ylabel="ГиБ")
    integer_axis(axis, radii)
    legend(axis)


def exact_memory_figure(data, canvas, rows):
    figure, (axis,) = canvas.figure(1, size=(8, 4.6))
    metrics = [
        ("device_live_bytes", "-", "Рабочие данные GPU"),
        ("device_reserved_bytes", "-.", "Ёмкость буферов GPU"),
        ("host_result_bytes", "--", "Результат на хосте"),
    ]
    for index, output in enumerate(OUTPUTS):
        series = sorted((row for row in rows if row["output"] == output), key=lambda row: row["radius"])
        for field, style, label in metrics:
            points = [(row["radius"], row[field] / 2**30) for row in series if row[field]]
            if points:
                axis.plot(*zip(*points), color=data.colors[index], linestyle=style,
                          label=f"{label}, {NAMES[output]}")
    for limit in sorted({row["device_limit_bytes"] for row in rows if row["device_limit_bytes"]}):
        axis.axhline(limit / 2**30, color="0.3", linestyle=":", label="Лимит памяти GPU")
    memory_axes(axis, [row["radius"] for row in rows])
    canvas.save(figure, "", "Ёмкость буферов не включает контекст и резервы пула CUDA")


def measured_cuda_memory_figures(data, canvas):
    sizes = data.optional(data.cuda_memory, canvas, "CUDA buffer counts")
    usage = data.optional(data.usage, canvas, "NVML device memory") if sizes else None
    if not usage:
        return False

    points = []
    for key, size in sizes.items():
        trace = usage.get(key, {}).get(0, ())
        peak = max((point["device_memory_mib"] for point in trace
                    if point["device_memory_mib"] is not None), default=None)
        if peak is not None:
            points.append({**size, "observed_mib": peak})
    for index, ((root, words), series) in enumerate(grouped(points, ["root", "words"]), 1):
        figure, (axis,) = canvas.figure(1, size=(6.7, 3.75))
        radii = sorted({row["radius"] for row in series})
        fields = (
            ("device_live_bytes", 2**20, "s", "Живые данные"),
            ("device_reserved_bytes", 2**20, "D", "Ёмкость буферов"),
            ("observed_mib", 1, "o", "Максимум NVML"),
        )
        for fmt, output in enumerate(OUTPUTS):
            rows = [r for r in series if r["output"] == output]
            for field, divisor, marker, label in fields:
                found = sorted((r["radius"], r[field] / divisor) for r in rows if r[field])
                if found:
                    x, y = zip(*found)
                    axis.scatter([d + (-0.08, 0.08)[fmt] for d in x], y,
                                 marker=marker, s=35, color=data.colors[fmt],
                                 label=f"{NAMES[output]} · {label}")
        axis.set(xlabel="Радиус", ylabel="Память GPU, МиБ", yscale="log")
        plain_log_ticks(axis, "y", *axis.get_ylim())
        integer_axis(axis, radii)
        if len(radii) == 1:
            axis.set_xlim(radii[0]-0.36, radii[0]+0.36)
        legend(axis)
        figure.suptitle(f"CUDA · {words} маш. сл. на координату")
        canvas.save(figure, f"cuda-{index}",
                    "Максимум NVML относится ко всему устройству")
    if not points:
        canvas.note("no NVML samples matching the standalone CUDA memory table")
    return bool(points)


@plot("R8", "Память в зависимости от радиуса")
def memory_against_radius(data, canvas):
    exact = data.optional(data.memory, canvas, "exact memory counts")
    if exact:
        exact_memory_figure(data, canvas, exact)
    measured = data.mode == "server" and measured_cuda_memory_figures(data, canvas)
    if not exact and not measured:
        raise Missing("; ".join(canvas.notes))


@plot("R9", "Время в зависимости от длины координат")
def time_against_width(data, canvas):
    rows = [row for row in data.rows() if "words" in row]
    if not rows:
        raise Missing("samples.csv has no words column")
    keys = ["radius"] + ROOT_KEYS
    drawn = False
    table = None
    for values, group in grouped(rows, keys):
        series = measured_series(group, "words", canvas)
        if not series:
            continue
        if table is None:
            table = data.optional(data.analytical, canvas, "analytical predictions") or {}
        figure, axis, analytical = time_plot(data, canvas, series, "words", table)
        axis.set_xlabel("Машинных слов в наибольшей координате, W")
        figure.suptitle(group_name(keys, values))
        canvas.save(figure, group_file(values), footer(data, "measured", analytical) + BEST)
        drawn = True
    if not drawn:
        raise Missing("no input group with one radius and two or more coordinate widths")


@plot("R10", "Ускорение MPI + CUDA относительно CUDA")
def distributed_against_device(data, canvas):
    summary = data.summary()
    devices = {
        (row["job"], row["case"], row["output"]): row for row in summary if row["backend"] == "cuda"
    }
    found = defaultdict(dict)
    for row in summary:
        if row["backend"] != "cuda_mpi" or row.get("study") == "weak":
            continue
        device = devices.get((row["job"], row["case"], row["output"]))
        common = sorted(set(row["block_medians"]) & set(device["block_medians"])) if device else []
        series = found[(row["case"], row["output"])]
        if common and row["ranks"] not in series:
            ratios = [
                device["block_medians"][block] / row["block_medians"][block] for block in common
            ]
            center, low, high = spread(ratios)
            series[row["ranks"]] = dict(
                row, relative=center, relative_q1=low, relative_q3=high, device=device
            )
    found = {key: rows for key, rows in found.items() if rows}
    if not found:
        raise Missing("no collection measured CUDA and MPI + CUDA on the same input")
    case = largest_case([next(iter(rows.values())) for rows in found.values()])
    figure, axes = canvas.figure(2, size=(8.3, 4.1))
    for output in OUTPUTS:
        rows = sorted(found.get((case, output), {}).values(), key=lambda row: row["ranks"])
        if not rows:
            continue
        ranks = [row["ranks"] for row in rows]
        label = LABELS[("cuda_mpi", output)]
        color = errorbar(axes[0], ranks, rows, "relative", label=NAMES[output])[0].get_color()
        paired = [row for row in rows if row["speedup"] is not None]
        if paired:
            errorbar(
                axes[1],
                [row["ranks"] for row in paired],
                paired,
                "speedup",
                color=color,
                label=label,
            )
        device = rows[0]["device"]
        if device["speedup"] is not None:
            axes[1].axhline(
                device["speedup"], color=color, linestyle="--", label=LABELS[("cuda", output)]
            )
    axes[0].set(ylabel=r"$T_{CUDA} / T_{MPI + CUDA}$")
    axes[1].set(ylabel=r"Ускорение $S = T_{seq} / T$")
    for axis in axes:
        axis.axhline(1, color="0.5", linestyle=":")
        axis.set_xlabel(MODES[data.mode]["ranks"])
        integer_axis(
            axis,
            [
                row["ranks"]
                for rows in found.values()
                for row in rows.values()
                if row["case"] == case
            ],
        )
        if axis.get_legend_handles_labels()[0]:
            legend(axis, columns=1)
    figure.suptitle(case + "; парные отношения времён")
    canvas.save(figure, case, footer(data, "measured"))


def style(matplotlib):
    from plot_style import apply_style

    apply_style(matplotlib)
    return [entry["color"] for entry in matplotlib.rcParams["axes.prop_cycle"]]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=sorted(MODES),
        required=True,
        help="local: runs on this computer; server: runs downloaded from Lomonosov-2",
    )
    parser.add_argument(
        "--results", type=Path, help="directory with samples.csv and the other measured tables"
    )
    parser.add_argument(
        "--exact",
        type=Path,
        default=PROJECT / "build/exact",
        help="directory with the exact tables of the C++ generators (default: build/exact)",
    )
    parser.add_argument("--output", type=Path, help="default: plots/<mode>")
    parser.add_argument("--job-digest", type=Path, help="saved Task Job Digest HTML; draws a separate job-wide W7 overview")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="include collections whose manifest is not complete",
    )
    args = parser.parse_args()
    if args.job_digest is not None and (args.mode != "server" or not args.job_digest.is_file()):
        parser.error("--job-digest needs --mode server and an existing HTML file")
    for name in ["results", "exact"]:
        if getattr(args, name) is not None and not getattr(args, name).is_dir():
            parser.error(f"not a directory: {getattr(args, name)}")
    return args


def draw_plots(data, output, pyplot):
    records = []
    for identifier, title, function in PLOTS:
        canvas = Canvas(pyplot, output, identifier)
        try:
            function(data, canvas)
            status = "partial" if canvas.notes else "drawn"
        except Missing as reason:
            status, canvas.notes = "missing", [str(reason)]
        except Invalid as reason:
            status, canvas.notes = "invalid", [str(reason)]
            if str(reason) not in data.errors:
                data.errors.append(str(reason))
        finally:
            pyplot.close("all")
        records.append(
            {
                "id": identifier,
                "title": title,
                "status": status,
                "files": canvas.files,
                "notes": canvas.notes,
            }
        )
        if identifier == "W4":
            records.append(dict(records[-1], id="R1", notes=["the report uses W4"] + canvas.notes))
    return records


def write_summary(data, output):
    try:
        rows = data.summary()
    except (Missing, Invalid):
        rows = []
    summary = output / "summary.csv"
    summary.unlink(missing_ok=True)
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row if key != "block_medians"))
        with summary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(
                {key: value for key, value in row.items() if key != "block_medians"} for row in rows
            )
    return len(rows)


def main():
    args = parse_args()
    output = args.output or Path("plots") / args.mode
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    if status_path.is_file():
        for record in json.loads(status_path.read_text(encoding="utf-8"))["plots"]:
            for name in record["files"]:
                for path in [output / name, (output / name).with_suffix(".png")]:
                    path.unlink(missing_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output.resolve() / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    data = Data(args.mode, args.exact, args.results, args.allow_partial, args.job_digest)
    data.colors = style(matplotlib)
    records = draw_plots(data, output, pyplot)
    configurations = write_summary(data, output)
    status = {
        "mode": args.mode,
        "exact": str(args.exact) if args.exact else None,
        "results": str(args.results) if args.results else None,
        "configurations": configurations,
        "plots": records,
        "errors": data.errors,
        "notes": data.notes,
    }
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for record in records:
        print(f"{record['id']:<4} {record['status']:<8} {', '.join(record['files'])}")
        for note in record["notes"]:
            print("              " + note)
    for heading, lines in [("Errors", data.errors), ("Notes", data.notes)]:
        if lines:
            print(heading + ":\n" + "\n".join("  " + line for line in lines))
    print(f"Status: {status_path}")
    return 1 if data.errors else 0


if __name__ == "__main__":
    sys.exit(main())
