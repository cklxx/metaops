"""Export honest CPU API trajectory plots from paired NSYS SQLite captures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from trajectory import canonical, load

p = argparse.ArgumentParser()
p.add_argument("results", type=Path)
p.add_argument("--mock", default="mock-final")
a = p.parse_args()
out = a.results / "analysis"
out.mkdir(exist_ok=True)
data = {k: load(a.results / tag, k) for k, tag in [("native", "native"), ("mock", a.mock)]}
colors = {"native": "#1769aa", "mock": "#db6d21"}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"}
)
report = {}
for mode, ds in data.items():
    report[mode] = [
        {"label": r["label"], "duration_ms": r["duration_ms"], "threads": r["summary"]}
        for r in ds["requests"]
    ]
(out / "steady-summary.json").write_text(json.dumps(report, indent=2) + "\n")
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
for mode, ds in data.items():
    req = ds["requests"]
    x = np.arange(1, len(req) + 1)
    axes[0, 0].plot(x, [r["duration_ms"] for r in req], "o-", color=colors[mode], label=mode)
    axes[0, 1].plot(x, [r["summary"]["execute"]["count"] for r in req], "o-", color=colors[mode], label=mode)
    for r in req:
        rows = r["rows"]["execute"]
        t = np.array([(e["start"] - r["start"]) / (r["end"] - r["start"]) for e in rows])
        n = np.arange(1, len(rows) + 1)
        axes[1, 0].plot(
            t[:: max(1, len(t) // 1500)], n[:: max(1, len(t) // 1500)], color=colors[mode], alpha=0.65
        )
        spans = [s for s in r["spans"] if s["label"] == "transformer"]
        axes[1, 1].plot(
            np.arange(1, len(spans) + 1),
            [(s["end"] - s["start"]) / 1e6 for s in spans],
            ".-",
            color=colors[mode],
            alpha=0.65,
        )
axes[0, 0].set(
    title="Measured request duration", xlabel="Request after 2 warmups", ylabel="CPU wall time (ms)"
)
axes[0, 0].legend()
axes[0, 1].set(title="Execution-thread Runtime API count", xlabel="Measured request", ylabel="API entries")
axes[0, 1].legend()
axes[1, 0].set(
    title="Cumulative Runtime trajectory", xlabel="Fraction of each request wall time", ylabel="API entries"
)
axes[1, 1].set(title="Transformer phase durations", xlabel="Denoising step", ylabel="CPU wall time (ms)")
fig.suptitle("vLLM steady-state traces — CPU API observation, not GPU timing equivalence", fontsize=14)
fig.savefig(out / "steady-overview.png", dpi=170)
fig.savefig(out / "steady-overview.svg")
plt.close(fig)
# A representative middle request, with independent time axes. No artificial
# rescaling is used for CPU event durations; the overview labels normalized time.
fig, axes = plt.subplots(2, 2, figsize=(16, 8), layout="constrained")
levels = {"launch": 5, "copy": 4, "memset": 3, "sync": 2, "event": 1, "query": 0}
palette = ["#bbbbbb", "#9467bd", "#d62728", "#17becf", "#2ca02c", "#1f77b4"]


def category(name):
    n = canonical(name)
    if "Launch" in n:
        return "launch"
    if "Memcpy" in n:
        return "copy"
    if "Memset" in n:
        return "memset"
    if "Synchronize" in n:
        return "sync"
    if "Event" in n:
        return "event"
    return "query"


for column, (mode, ds) in enumerate(data.items()):
    r = ds["requests"][len(ds["requests"]) // 2]
    for row, role in enumerate(("main", "execute")):
        ax = axes[row, column]
        rows = r["rows"][role]
        for cat, level in levels.items():
            ev = [x for x in rows if category(x["name"]) == cat]
            if cat == "query":
                ev = ev[:: max(1, len(ev) // 3000)]
            xs = [(e["start"] - r["start"]) / 1e6 for e in ev]
            ends = [(e["end"] - r["start"]) / 1e6 for e in ev]
            ax.scatter(
                xs,
                [level] * len(xs),
                s=3 if role == "main" else 1.6,
                alpha=0.6,
                color=palette[level],
                rasterized=True,
            )
            ax.hlines([level] * len(xs), xs, ends, color=palette[level], linewidth=0.6, alpha=0.35)
        for span in r["spans"]:
            if span["label"] in ("transformer", "decode"):
                ax.axvspan(
                    (span["start"] - r["start"]) / 1e6,
                    (span["end"] - r["start"]) / 1e6,
                    color="#999999",
                    alpha=0.08,
                )
                if role == "execute":
                    ax.text((span["start"] - r["start"]) / 1e6, 5.5, span["label"], fontsize=7)
        ax.set(
            yticks=list(levels.values()),
            yticklabels=list(levels),
            ylim=(-0.6, 6.3),
            xlim=(0, r["duration_ms"]),
            xlabel="Time since request entry (ms)",
            title=f"{mode} / {role}: {len(rows):,} Runtime entries",
        )
fig.suptitle("Steady request trajectories by API family — independent wall-time axes", fontsize=14)
fig.supxlabel(
    "Dots: entry; horizontal segments: entry-to-exit host ranges. Query dots sampled; counts use all events.",
    fontsize=9,
)
fig.savefig(out / "steady-tracks.png", dpi=170)
fig.savefig(out / "steady-tracks.svg")
plt.close(fig)
print(out)
