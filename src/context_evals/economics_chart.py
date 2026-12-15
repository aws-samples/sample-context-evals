# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The break-even chart: for each AWS Context arm (F, G, or a router escalating to one) and model, its monthly
net advantage over the best of the cheaper arms (C, D, E) across monthly question volume.

Two bands per panel, one at each end of the cost-of-error range; each band spans value_correct from low to high.
Every group's value and cost of error move together between their low and high ends. An arm's margin per
question is linear in both, so it's interpolated exactly from the four corner scenarios. Above zero, the
Context arm is ahead.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# The dataviz reference palette's first two categorical slots (validated as a pair), its inks and hairlines.
LOW_ERROR, HIGH_ERROR = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STEPS = 21  # points across the value_correct range


def _margin(arm: dict, t_value: float, t_error: float) -> float:
    m = arm["per_question"]["margin_usd"]
    base = m["value_low/error_low"]
    return (base + t_value * (m["value_high/error_low"] - base)
            + t_error * (m["value_low/error_high"] - base))


def _net(arm: dict, q: float, t_value: float, t_error: float) -> float:
    return q * _margin(arm, t_value, t_error) - arm["tco"]["fixed_per_month_usd"]


def _advantage(arms: dict, x: str, alternatives: list[str], q: float, t_value: float, t_error: float) -> float:
    return _net(arms[x], q, t_value, t_error) - max(_net(arms[y], q, t_value, t_error) for y in alternatives)


def _volumes(lo: float, hi: float, n: int = 200) -> list[float]:
    a, b = math.log10(lo), math.log10(hi)
    return [10 ** (a + (b - a) * i / (n - 1)) for i in range(n)]


def _usd(v: float, _pos=None) -> str:
    s = "-" if v < 0 else ""
    v = abs(v)
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if v >= div:
            return f"{s}${v / div:g}{unit}"
    return f"{s}${v:g}"


def _count(v: float, _pos=None) -> str:
    for unit, div in (("M", 1e6), ("k", 1e3)):
        if v >= div:
            return f"{v / div:g}{unit}"
    return f"{v:g}"


def panels(result: dict) -> list[tuple[str, str, list[str]]]:
    """(model, candidate arm, alternatives) for every panel the chart draws."""
    out = []
    for model, m in result["models"].items():
        be = m["break_even"]
        if be["alternatives"]:
            out += [(model, x, be["alternatives"]) for x in be["candidates"]]
    return out


def plot(result: dict, ws: dict, path: Path) -> Path | None:
    """Draw the chart to `path` (PNG). Returns None, drawing nothing, when no panel has both a Context arm and a
    cheaper arm."""
    todo = panels(result)
    if not todo:
        return None
    vol = result["volume"]
    qs = _volumes(max(vol["min"], 1), vol["max"])
    cols = min(3, len(todo))
    rows = math.ceil(len(todo) / cols)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2})
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows + 0.9), squeeze=False, sharey=True)
    for ax in axes.flat[len(todo):]:
        ax.set_visible(False)
    peak = 1.0
    for ax, (model, x, alternatives) in zip(axes.flat, todo):
        arms = result["models"][model]["arms"]
        for t_error, color, label in ((0.0, LOW_ERROR, "cost of error low"), (1.0, HIGH_ERROR, "cost of error high")):
            bands = [[_advantage(arms, x, alternatives, q, i / (STEPS - 1), t_error) for i in range(STEPS)]
                     for q in qs]
            lo, hi = [min(b) for b in bands], [max(b) for b in bands]
            peak = max(peak, *(abs(v) for v in lo + hi))
            ax.fill_between(qs, lo, hi, color=color, alpha=0.28, linewidth=0, label=f"{label} (value low to high)")
            ax.plot(qs, lo, color=color, linewidth=1.5)
            ax.plot(qs, hi, color=color, linewidth=1.5)
            # The exact break-even volumes in this band's two corner scenarios, on the zero line.
            be = result["models"][model]["break_even"]["vs_best_alternative"][x]
            for s in (f"value_low/error_{'low' if t_error == 0 else 'high'}",
                      f"value_high/error_{'low' if t_error == 0 else 'high'}"):
                w = be[s]
                for q in ([w["wins_from_q"], w["wins_to_q"]] if w else []):
                    if q and vol["min"] <= q <= vol["max"]:
                        ax.plot([q], [0], marker="o", markersize=6, color=color, markeredgecolor="white",
                                markeredgewidth=1.5, zorder=5)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        if vol.get("expected"):
            ax.axvline(vol["expected"], color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
            ax.annotate("expected", (vol["expected"], 0), xycoords=("data", "axes fraction"),
                        xytext=(3, 3), textcoords="offset points", color=INK_2, fontsize=7.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(_count))
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        vs = ", ".join(_label(arms, y) for y in alternatives)
        ax.set_title(f"{_label(arms, x)} vs best of {vs}\nmodel {model}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Questions a month")
    for ax in axes[:, 0]:
        ax.set_ylabel("Monthly net advantage (USD, symmetric log)")
    for ax in axes.flat[:len(todo)]:
        ax.set_yscale("symlog", linthresh=max(10.0, peak / 1e4))
        ax.yaxis.set_major_formatter(FuncFormatter(_usd))
        ax.text(0.02, 0.98, "Context arm ahead ↑", transform=ax.transAxes, ha="left", va="top",
                color=INK_2, fontsize=7.5)
        ax.text(0.02, 0.02, "cheaper arm ahead ↓", transform=ax.transAxes, ha="left", va="bottom",
                color=INK_2, fontsize=7.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", color=INK_2, linestyle="none", markersize=6,
                              markeredgecolor="white"))
    labels.append("break-even volume")
    title = "Break-even: where AWS Context arms beat the cheaper arms"
    notes = []
    if any(result["models"][m]["break_even"]["estimated"] for m, _, _ in todo):
        notes.append("ESTIMATED: rests on estimated AWS per-call rates or worksheet costs (no pricing run)")
    if not result["customer_facing"]:
        notes.append("NOT CUSTOMER-FACING: includes synthetic-benchmark curation hours")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    top = 1 - 0.75 / fig.get_figheight()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, top + 0.35 / fig.get_figheight()),
               frameon=False, ncols=3, fontsize=8)
    if notes:
        fig.text(0.01, 0.01, "  ".join(notes), color=INK_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, top))
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _label(arms: dict, arm: str) -> str:
    lt = arms[arm].get("letter")
    return f"{arm} (arm {lt})" if lt else arm
