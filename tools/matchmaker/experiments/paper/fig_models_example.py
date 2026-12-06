"""Design figure, panel (b): Matchmaker's recommendation on one held-out circuit, in the plane of predicted time per
shot (x) and predicted LER (y). Each applicable decoder is a point at (median time, best LER x median regret), with
its time interval [q10, q90] and a whisker up to its pessimistic LER (best LER x 80% regret quantile, which the
"cheapest" objective tests); the band marks the "accurate" objective's tie (within TIE of the lowest predicted LER),
the dashed line the "cheapest" objective's tolerance (1.5x). The circuit is predicted by a model that never saw its
code (the 10-fold held-out cache), and the measured outcome is written into the JSON.

    ~/Documents/GitHub/qec-matchmaker/.venv/bin/python experiments/paper/fig_models_example.py

Needs the qec-matchmaker venv (pandas 3: the cache is a pandas-3 pickle) with tools/matchmaker on sys.path.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from _style import (apply, DECODER_COLOR, DECODER_NAME, MATCHMAKER, MUTED, INK, INK2, OUT, MARKERS, save)
import matplotlib.pyplot as plt
from qec_matchmaker.recommend import recommend, TIE, TOLERANCE

CIRCUIT = "sweep_bposd_tuned/circuit.noise_scaling.code=hh.distance=3.cycles=3.backend=real_loon.error_type=real_flamingo"
CACHE = ROOT / "experiments/cache/cv_code_d91b1e55a5c2.pkl"
CONFIDENCE = 0.8                 # the package defaults: TIE 1.1, TOLERANCE 1.5


def main():
    p = pd.read_pickle(CACHE)
    g = p[p.circuit_key == CIRCUIT].copy()
    assert len(g), CIRCUIT
    acc = recommend(g, "accurate")
    chp = recommend(g, "cheapest", tolerance=TOLERANCE, confidence=CONFIDENCE)
    app = g[g.applicable.astype(bool)].copy()
    app["pess"] = app.ler_q50 * app[f"regret_q{round(100 * CONFIDENCE)}"]
    lowest = app.ler_decoder_q50.min()

    d = pd.read_csv(ROOT / "data/dataset.csv", low_memory=False)
    m = d[(d.circuit_key == CIRCUIT) & (d.status == "measured") & (d.ms_per_shot > 0)].copy()
    best = m.loc[m.ler.idxmin()]
    m["good"] = m.ler_low <= best.ler_high
    cheapest_good = m[m.good].sort_values("ms_per_shot").iloc[0]

    apply()
    fig, ax = plt.subplots(figsize=(2.3, 1.85))
    lo, hi = lowest * 0.93, max(app.pess.max(), TOLERANCE * lowest) * 1.05
    ax.axhspan(lowest, TIE * lowest, color=MATCHMAKER, alpha=0.13, lw=0, zorder=0)
    ax.axhline(TOLERANCE * lowest, color=MATCHMAKER, lw=0.8, ls="--", zorder=1)
    ax.text(1.4e-4, lowest * 1.004, f"tie: ≤{TIE:g}× lowest", fontsize=5.5, color=MATCHMAKER, va="bottom")
    ax.text(1.4e-4, TOLERANCE * lowest * 1.004, f"tolerance: {TOLERANCE:g}× lowest", fontsize=5.5,
            color=MATCHMAKER, va="bottom")
    order = [k for k in ["mwpm", "mwpm_corr", "mwpf", "bposd", "bposd_tuned", "bplsd", "belief_find", "relay_bp",
                         "gari", "gari_pp", "tesseract"] if k in set(app.decoder)]
    place = {"tesseract": (5, -3, "left"), "bposd_tuned": (-5, -4, "right"), "relay_bp": (-5, 0, "right"),
             "mwpf": (5, 3, "left"), "bposd": (0, -7, "center"), "bplsd": (-6, 2, "right"),
             "belief_find": (5, 0, "left"), "gari": (-5, 0, "right"), "gari_pp": (5, 3, "left")}
    for i, k in enumerate(order):
        r = app[app.decoder == k].iloc[0]
        c = DECODER_COLOR[k]
        ax.plot([r.ms_q10, r.ms_q90], [r.ler_decoder_q50] * 2, color=c, lw=0.8, zorder=2)
        ax.plot([r.ms_q50] * 2, [r.ler_decoder_q50, r.pess], color=c, lw=0.8, ls=":", zorder=2)
        chosen = k in (acc.decoder, chp.decoder)
        ax.scatter(r.ms_q50, r.ler_decoder_q50, s=26 if chosen else 15, marker=MARKERS[i % len(MARKERS)], color=c,
                   edgecolor="black", lw=0.8 if chosen else 0.4, zorder=3)
        if chosen:
            continue                      # the objective's label names it
        dx, dy, ha = place.get(k, (4, 0, "left"))
        ax.annotate(DECODER_NAME[k], (r.ms_q50, r.ler_decoder_q50), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=5.3, color=INK2)
    for obj, rec, y in (("accurate", acc, lowest * 0.955), ("cheapest", chp, app.pess.max() * 1.025)):
        r = app[app.decoder == rec.decoder].iloc[0]
        ax.annotate(f"{obj}: {DECODER_NAME[rec.decoder]}", (r.ms_q50, r.ler_decoder_q50), xytext=(1.3e-4, y),
                    textcoords="data", ha="left", va="center", fontsize=6, fontweight="bold", color=MATCHMAKER,
                    arrowprops=dict(arrowstyle="-|>", color=MATCHMAKER, lw=0.7, shrinkA=1, shrinkB=4,
                                    mutation_scale=5))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1e-4, 30)
    ticks = [0.14, 0.16, 0.18, 0.20, 0.22]
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10], ["$10^{-3}$", "$10^{-2}$", "0.1", "1", "10"])
    ax.set_xlabel("Predicted time per shot (ms; q10–q90)")
    ax.set_ylabel("Predicted LER (median; dotted: q80)")
    fig.tight_layout(pad=0.2)
    save(fig, "fig_models_example")

    out = {
        "circuit": CIRCUIT, "code": "heavy-hex", "distance": 3, "device": "IBM Loon (real_loon)", "noise": "real_flamingo",
        "detectors": int(best.detectors), "fold_held_out": int(g.fold.iloc[0]),
        "p_above": float(g.p_above.iloc[0]),
        "best_ler_pred_q10_q50_q90": [float(g.ler_q10.iloc[0]), float(g.ler_q50.iloc[0]), float(g.ler_q90.iloc[0])],
        "lowest_predicted_decoder": app.sort_values("ler_decoder_q50").decoder.iloc[0],
        "lowest_predicted_ler": float(lowest), "tie": TIE, "tolerance": TOLERANCE, "confidence": CONFIDENCE,
        "not_applicable": sorted(g[~g.applicable.astype(bool)].decoder),
        "accurate": acc.decoder, "accurate_reason": acc.reason,
        "cheapest": chp.decoder, "cheapest_reason": chp.reason,
        "measured_best": {"decoder": best.decoder, "ler": float(best.ler)},
        "measured_cheapest_good_enough": {"decoder": cheapest_good.decoder, "ms_per_shot": float(cheapest_good.ms_per_shot)},
        "measured": m[["decoder", "ler", "ler_low", "ler_high", "ms_per_shot", "good"]].to_dict("records"),
        "predicted": app[["decoder", "ler_decoder_q50", "pess", "ms_q10", "ms_q50", "ms_q90"]].to_dict("records"),
    }
    (OUT / "fig_models_example.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("accurate", "cheapest", "measured_cheapest_good_enough", "measured_best",
                                          "lowest_predicted_decoder", "best_ler_pred_q10_q50_q90", "not_applicable")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
