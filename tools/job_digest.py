"""Read the accessible chart tables in a saved Lomonosov Task Job Digest page.

The rows are job-wide aggregates, never per-rank or per-invocation samples.
No JavaScript is executed and no network request is made.
"""

import math
import re
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

SENSORS = ("cpu_user", "gpu_load", "ib_rcv_data_mpi", "ib_xmit_data_mpi")
STATISTICS = ("min", "max", "avg", "avg_min", "avg_max")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
MSK = timezone(timedelta(hours=3))


class ChartTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.graph = None
        self.depth = 0
        self.cell = None
        self.row = []
        self.metadata = {}
        self.tables = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif "graph" in attrs.get("class", "").split():
                self.graph = attrs.get("id")
                self.depth = 1
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            if self.graph in SENSORS:
                self.tables.setdefault(self.graph, []).append(self.row)
            elif self.graph is None and len(self.row) == 2:
                self.metadata[self.row[0]] = self.row[1]
        if tag == "div" and self.depth:
            self.depth -= 1
            if not self.depth:
                self.graph = None


def timestamp(text):
    day, month, year, clock, zone = text.replace(",", "").split()
    if zone != "MSK":
        raise ValueError(f"unknown chart timezone: {zone}")
    hour, minute = map(int, clock.split(":"))
    return datetime(
        int(year), MONTHS.index(month) + 1, int(day), hour, minute, tzinfo=MSK
    ).timestamp()


def value(text):
    if text in ("", "None", "null", "-"):
        return None
    number = float(text.replace(",", ""))
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid monitoring value: {text}")
    return number


def read_job_digest(path):
    page = ChartTables()
    page.feed(path.read_text(encoding="utf-8"))
    page.close()

    def epoch(name):
        found = re.search(r"\(\s*(\d+)\s*\)", page.metadata[name])
        if found is None:
            raise ValueError(f"missing epoch in {name}")
        return int(found[1])

    job = int(page.metadata["job id"])
    start, end = epoch("start"), epoch("end")
    nodes = int(page.metadata["number of nodes"])
    if job < 1 or nodes < 1 or start >= end:
        raise ValueError("invalid job identity or time interval")
    metrics = {}
    for name, table in page.tables.items():
        if table[0] != ["time", *STATISTICS]:
            raise ValueError(f"unexpected chart columns for {name}")
        points = []
        for row in table[1:]:
            if len(row) != 6:
                raise ValueError(f"incomplete chart row for {name}")
            time = timestamp(row[0])
            if not start <= time <= end:
                raise ValueError(f"chart time outside the job: {row[0]}")
            point = dict(
                zip(STATISTICS, map(value, row[1:]), strict=True),
                elapsed_seconds=time - start,
            )
            if points and point["elapsed_seconds"] <= points[-1]["elapsed_seconds"]:
                raise ValueError(f"unordered chart times for {name}")
            points.append(point)
        if points:
            metrics[name] = points
    if not metrics:
        raise ValueError("no saved accessible monitoring tables found")
    return dict(
        job_id=job, start=start, end=end, nodes=nodes,
        state=page.metadata.get("state"), metrics=metrics,
    )
