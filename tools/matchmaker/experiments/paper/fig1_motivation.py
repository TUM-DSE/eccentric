"""Page-1 figure for the Matchmaker paper: decoder-choice policies on held-out codes.

Circuits: the ones on which BP-OSD, BP-LSD, BeliefFind, Relay-BP and Tesseract were all measured (metrics.json's
"complete" set), scored as in qec_matchmaker.evaluate: a decoder is good enough when its ler_low <= the best
measured decoder's ler_high; time is relative to the cheapest good-enough decoder's ms per shot; a choice not run
on a circuit falls back to BP-OSD. Fixed policies are computed here from data/dataset.csv; Matchmaker's points
come from reports/metrics.json (10-fold GroupKFold over codes, so every circuit's code is unseen).

    python experiments/paper/fig1_motivation.py      # writes fig1_motivation.{pdf,png} and .json next to this file
                                                      # (and copies the PDF to the paper's figures/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _style import BASELINE, BETTER, COL, INK, INK2, MATCHMAKER, apply, plt, save

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COMPLETE = {"bposd", "bplsd", "belief_find", "relay_bp", "tesseract"}


def table():
    d = pd.read_csv(ROOT / "data/dataset.csv", low_memory=False)
    m = d[(d.status == "measured") & (d.ms_per_shot > 0)]
    m = m[m.groupby("circuit_key").decoder.transform("size") >= 2].copy()
    has = m.groupby("circuit_key").decoder.agg(set)
    m = m[m.circuit_key.isin(has[has.apply(lambda s: COMPLETE <= s)].index)]
    best_high = m.loc[m.groupby("circuit_key").ler.idxmin()].set_index("circuit_key").ler_high
    m["good"] = m.ler_low <= m.circuit_key.map(best_high)
    cheapest = m[m.good].groupby("circuit_key").ms_per_shot.min()
    m["time"] = m.ms_per_shot / m.circuit_key.map(cheapest)
    return m, has


def score(m, choice):
    rows = m.set_index(["circuit_key", "decoder"])
    out = []
    for key, dec in choice.items():
        r = rows.loc[(key, dec if (key, dec) in rows.index else "bposd")]
        out.append((r.good, r.time))
    g, t = zip(*out)
    return float(np.mean(g)), float(np.median(t))


def family_table(m):
    """For each code, the decoder that did best on the OTHER codes of its family (cheapest with >= 90% good enough,
    else the most often good enough): what an expert would pick for a new code without benchmarking it"""
    choice = {}
    for code, cs in m.groupby("code"):
        other = m[(m.code != code) & (m.family == cs.family.iloc[0])]
        if other.empty:
            other = m[m.code != code]
        s = other.groupby("decoder").agg(g=("good", "mean"), t=("time", "median"), n=("good", "size"))
        s = s[s.n >= 0.5 * other.circuit_key.nunique()]
        ok = s[s.g >= 0.9]
        dec = ok.t.idxmin() if len(ok) else s.sort_values(["g", "t"], ascending=[False, True]).index[0]
        choice.update({k: dec for k in cs.circuit_key.unique()})
    return choice


def points():
    m, has = table()
    keys = m.circuit_key.unique()
    fixed = {
        "Always BP-OSD": "bposd",
        "Always tuned BP-OSD": "bposd_tuned",
        "Always Relay-BP": "relay_bp",
        "Always Tesseract": "tesseract",
    }
    pts = {name: score(m, {k: dec for k in keys}) for name, dec in fixed.items()}
    pts["Rule of thumb"] = score(m, {k: "mwpm_corr" if "mwpm_corr" in has[k] else "bposd_tuned" for k in keys})
    pts["Family's best"] = score(m, family_table(m))
    rec = json.loads((ROOT / "reports/metrics.json").read_text())["recommendation"]["complete"]
    assert rec["circuits"] == len(keys), (rec["circuits"], len(keys))
    for obj in ("accurate", "cheapest"):
        p = rec["policies"][f"recommend, {obj}"]
        pts[f"Matchmaker ({obj})"] = (p["good_enough"], p["median_time_vs_cheapest_good"])
    return pts, len(keys), m.code.nunique()


def draw(pts, n, codes):
    """Single column (3.33 in), drawn at final size so LaTeX does not rescale it"""
    apply()
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    ylo, yhi = 45, 108
    # shaded: at least 90% accurate within 2.5x of the cheapest accurate decoder
    ax.axvspan(0.85, 2.5, ymin=(90 - ylo) / (yhi - ylo), ymax=1, color=MATCHMAKER, alpha=0.08, lw=0)
    # label offsets (points) chosen to avoid collisions at the final size
    place = {"Always BP-OSD": (4, 0, "left"), "Always tuned BP-OSD": (3, 5.5, "left"),
             "Always Relay-BP": (4, -4, "left"), "Always Tesseract": (0, -7, "center"),
             "Rule of thumb": (4, -5, "left"), "Family's best": (4, -1, "left"),
             "Matchmaker (accurate)": (4, -6, "left")}
    for name, (g, t) in pts.items():
        if name == "Matchmaker (cheapest)":
            continue                  # Figure 1 shows the default objective; the tradeoff is in fig_objectives.py
        mm = name.startswith("Matchmaker")
        ax.scatter(t, 100 * g, s=26 if mm else 16, color=MATCHMAKER if mm else BASELINE, edgecolor="white",
                   lw=0.8, zorder=3)
        dx, dy, ha = place[name]
        ax.annotate("Matchmaker" if mm else name, (t, 100 * g), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=6.5, color=INK if mm else INK2, fontweight="bold" if mm else "normal")
    ax.scatter(1, 100, marker="*", s=40, color=INK, lw=0, zorder=3)
    ax.annotate("Ideal", (1, 100), xytext=(0, 5.5), textcoords="offset points", ha="center", va="center",
                fontsize=6.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 120)
    ax.set_ylim(ylo, yhi)
    ax.set_yticks(range(50, 101, 10))
    ax.set_xticks([1, 3, 10, 30, 100], ["1×", "3×", "10×", "30×", "100×"])
    ax.minorticks_off()
    ax.set_xlabel("Median decode time vs. cheapest accurate decoder")
    ax.set_ylabel("Circuits decoded accurately (%)")
    for x, which in ((0.27, "higher"), (0.73, "left")):
        ax.text(x, 1.02, {"higher": "Higher is better ↑", "left": "Lower is better ←"}[which],
                transform=ax.transAxes, ha="center", va="bottom", fontweight="bold", color=BETTER, fontsize=6)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.155, top=0.925)
    save(fig, "fig1_motivation")
    (OUT / "fig1_motivation.json").write_text(json.dumps(
        {"circuits": n, "codes": codes, "points": {k: {"good_enough": g, "median_time_vs_cheapest_good": t}
                                                   for k, (g, t) in pts.items()}}, indent=1))


if __name__ == "__main__":
    pts, n, codes = points()
    for k, (g, t) in pts.items():
        print(f"{k:24s} {100 * g:5.1f}%  {t:6.2f}x")
    draw(pts, n, codes)
