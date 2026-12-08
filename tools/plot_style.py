"""This project's typography, palette and measurement presentation."""

import json
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if not (PROJECT / "CMakeLists.txt").is_file():
    PROJECT = PROJECT.parent
THEME_PATH = PROJECT / "docs/visual-theme.json"
THEME = json.loads(THEME_PATH.read_text(encoding="utf-8"))


def finish_figure(figure):
    import numpy as np
    from matplotlib.text import Text

    for label in figure.findobj(Text):
        value = label.get_text()
        value = re.sub(r"\bweak-(\d+)\b", r"слабая масштабируемость, \1 процессов", value)
        for token, name in (("strong", "сильная масштабируемость"),
                            ("weak", "слабая масштабируемость")):
            value = re.sub(r"\b" + token + r"\b", name, value)
        label.set_text(value[:1].upper() + value[1:] if value.startswith(("сильная", "слабая")) else value)

    for axis in figure.axes:
        lines = [line.get_ydata(orig=False) for line in axis.lines if line.get_visible()]
        if not axis.axison or not lines:
            continue
        values = np.concatenate(lines)
        values = values[np.isfinite(values)]
        original = axis.get_ylim()
        low, high = sorted(original)
        at_low = np.any(np.isclose(values, low, rtol=1e-10, atol=(high-low)*1e-10))
        at_high = np.any(np.isclose(values, high, rtol=1e-10, atol=(high-low)*1e-10))
        if not (at_low or at_high):
            continue
        transform = axis.yaxis.get_transform()
        bounds = transform.transform(np.array([low, high]))
        pad = (bounds[1] - bounds[0]) * 0.035
        bounds += np.array([-pad if at_low else 0, pad if at_high else 0])
        limits = transform.inverted().transform(bounds)
        axis.set_ylim(limits[::-1] if original[0] > original[1] else limits)


def apply_style(matplotlib):
    from cycler import cycler
    from matplotlib import font_manager

    for path in sorted((PROJECT / "docs/fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(path)
    colors = ["#" + color for color in THEME["palette"]]
    matplotlib.rcParams.update(
        {
            "font.family": THEME["body_font"],
            "font.size": 11.5,
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "axes.labelsize": 11.5,
            "axes.labelcolor": "#" + THEME["ink"],
            "axes.edgecolor": "#" + THEME["rule"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "axes.prop_cycle": cycler(color=colors),
            "xtick.color": "#" + THEME["ink"],
            "ytick.color": "#" + THEME["ink"],
            "grid.color": "#" + THEME["grid"],
            "grid.linewidth": 0.65,
            "grid.linestyle": ":" if THEME["plot_kind"] == "horizontal" else "-",
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "lines.linewidth": 1.7,
            "lines.markersize": 5,
            "lines.markerfacecolor": "white",
            "lines.markeredgewidth": 1.1,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "path",
            "svg.hashsalt": THEME["id"],
            "pdf.fonttype": 42,
        }
    )
