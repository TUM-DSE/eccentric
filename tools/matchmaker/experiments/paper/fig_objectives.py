"""Evaluation figure (RQ2): the recommendation objectives as one accuracy-for-cost tradeoff curve, on held-out codes.

x: geometric-mean decode time of the choice relative to each circuit's cheapest good-enough decoder (log);
y: share of circuits on which the choice is good enough. The "accurate" objective with tie t chooses what the
"cheapest" objective chooses with tolerance t at 50% confidence (the fastest decoder whose median predicted LER is
within t of the lowest), so the 50% line runs through the accurate ties (1.0, 1.1) and the cheapest tolerances;
the 80% line tests the pessimistic LER instead. The defaults (accurate, tie 1.1; cheapest, 1.5x at 80%) are marked.

    ~/Documents/GitHub/qec-matchmaker/.venv/bin/python experiments/paper/fig_objectives.py [objective_sweep.csv]

Reads experiments/results/objective_sweep.csv (experiments/objective_sweep.py) unless a path is given.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

from _style import BETTER, COL, INK2, MATCHMAKER, MUTED, OUT, apply, save

SUBSET = "complete"            # the 1,950 circuits of Figure 1 (all five iterative decoders measured)
DEFAULTS = {("accurate", 1.1, 0.5), ("cheapest", 1.5, 0.8)}


def parse(policy):
    """'accurate tie=1.1' -> (accurate, 1.1, 0.5); 'cheapest tolerance=1.5 confidence=0.8' -> (cheapest, 1.5, 0.8)"""
    objective, *kv = policy.split()
    kv = dict(s.split("=") for s in kv)
    if objective == "accurate":
        return objective, float(kv["tie"]), 0.5
    return objective, float(kv["tolerance"]), float(kv["confidence"])


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments/results/objective_sweep.csv"
    s = pd.read_csv(path)
    s[["objective", "tolerance", "confidence"]] = s.policy.apply(lambda p: pd.Series(parse(p)))
    s["geomean_time"] = 10 ** s.mean_log10_time
    # the accurate ties >= 1.25 coincide with the cheapest tolerances at 50% (asserted), so each point is drawn once
    for subset, part in s.groupby("subset"):
        for t in (1.25, 1.5):
            a = part[(part.objective == "accurate") & (part.tolerance == t)]
            c = part[(part.objective == "cheapest") & (part.tolerance == t) & (part.confidence == 0.5)]
            if len(a) and len(c):
                assert np.isclose(a.good_enough.iloc[0], c.good_enough.iloc[0]), (subset, t)
                assert np.isclose(a.mean_log10_time.iloc[0], c.mean_log10_time.iloc[0]), (subset, t)

    apply()
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    out = {"source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "subset": SUBSET}
    d = s[s.subset == SUBSET]
    lines = {0.5: ("tie or tolerance, 50% confidence", "o", "-"), 0.8: ("tolerance, 80% confidence", "s", "--")}
    for conf, (label, marker, ls) in lines.items():
        g = d[(d.confidence == conf) & ~((d.objective == "accurate") & (d.tolerance >= 1.25))]
        g = g.sort_values("tolerance")
        ax.plot(g.geomean_time, g.good_enough, ls=ls, color=MATCHMAKER, lw=1.0, zorder=2)
        ax.scatter(g.geomean_time, g.good_enough, marker=marker, s=16, color="white", edgecolor=MATCHMAKER, lw=0.9,
                   zorder=3, label=label)
        for _, r in g.iterrows():
            key = (r.objective, r.tolerance, r.confidence)
            if key in DEFAULTS:
                ax.scatter(r.geomean_time, r.good_enough, marker=marker, s=34, color=MATCHMAKER, edgecolor="black",
                           lw=0.8, zorder=4)
            if r.tolerance == 3.0:
                continue                  # between 2x and 5x, where the points crowd
            dx, dy = (-4, 5) if conf == 0.5 else (5, -5)
            ax.annotate(f"{r.tolerance:g}×", (r.geomean_time, r.good_enough), xytext=(dx, dy),
                        textcoords="offset points", ha="right" if conf == 0.5 else "left", va="center",
                        fontsize=5.3, color=INK2)
        out[f"confidence_{conf:g}"] = g[["policy", "good_enough", "geomean_time", "median_time", "tesseract"]] \
            .round(4).to_dict("records")
    for (obj, tol, conf), text, xy, ha in ((("accurate", 1.1, 0.5), "accurate\n(default)", (-14, -26), "right"),
                                           (("cheapest", 1.5, 0.8), "cheapest\n(default)", (-16, 12), "right")):
        r = d[(d.objective == obj) & (d.tolerance == tol) & (d.confidence == conf)].iloc[0]
        ax.annotate(text, (r.geomean_time, r.good_enough), xytext=xy, textcoords="offset points", ha=ha,
                    va="center", fontsize=5.8, fontweight="bold", color=MATCHMAKER, linespacing=0.95,
                    arrowprops=dict(arrowstyle="-", color=MATCHMAKER, lw=0.6, shrinkA=0, shrinkB=3))
        out[f"default_{obj}"] = {"policy": r.policy, "good_enough": float(r.good_enough),
                                 "geomean_time": float(r.geomean_time), "median_time": float(r.median_time)}
    ax.axvline(1, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Geometric-mean time vs. the cheapest accurate decoder")
    ax.set_ylabel("Circuits decoded accurately")
    ax.legend(loc="lower right", fontsize=5.5, frameon=True, handletextpad=0.3, borderpad=0.3)
    for x, text in ((0.27, "Higher is better ↑"), (0.73, "Lower is better ←")):
        ax.text(x, 1.02, text, transform=ax.transAxes, ha="center", va="bottom", fontweight="bold", color=BETTER,
                fontsize=6)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_objectives")
    (OUT / "fig_objectives.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("default")}, indent=1))


if __name__ == "__main__":
    main()
