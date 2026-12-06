"""Figure 2 of the Matchmaker paper (motivation, "Why is choosing a decoder hard?"): three panels, measured data only.

(a) No decoder wins everywhere: per CPU decoder, the share of circuits on which it is good enough (its ler_low <=
    the best measured decoder's ler_high, as in fig1_motivation.table() and qec_matchmaker.evaluate) against its
    time per shot (median, 10th-90th percentile). Circuits: all with >= 2 measured decoders. A decoder's circuits
    are those it was measured on or timed out on; a timeout counts as not good enough. Decodes with low statistics
    or only an upper bound are left out, as in the evaluation, and so are decoders with fewer than MIN_DECODES
    measured decodes (MWPF), as in scripts/make_figures.py.
(b) The winner depends on the circuit: for the code families with the most circuits (rows) and the device groups
    with the most circuits (columns), the decoder that is most often the cheapest good-enough decoder of the
    cell's circuits, with its share; blank below MIN_CELL circuits.
(c) Most sweep hours are wasted: CPU-hours of ECCentric's sweep on the 3,146 circuits of
    experiments/results/end_to_end.json, split into the cheapest accurate decoder's decodes (the oracle's hours),
    the other decodes of circuits below threshold, and the decodes of circuits above threshold; the same split for
    always running Tesseract; the oracle. The totals are read from end_to_end.json; the split of Tesseract's
    below-threshold hours is recomputed from data/dataset.csv with end_to_end.py's accounting, and every recomputed
    total is checked against the file.

    python experiments/paper/fig2_motivation.py   # writes fig2_motivation.{pdf,png,json} here, PDF to the paper
"""
import json

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle

from _style import (BETTER, DECODER_COLOR, DECODER_NAME, DECODER_ORDER, INK, INK2, MUTED, OUT, ROOT, TEXT, apply,
                    plt, save)

MIN_DECODES = 50      # (a): decoders with fewer measured decodes are left out (as in scripts/make_figures.py)
MIN_CELL = 5          # (b): blank cells with fewer circuits
ROWS, COLS = 8, 8     # (b): at most this many families and device groups
ABOVE = 0.5           # models.ABOVE: best LER above it = above threshold
RATED = ("measured", "low statistics", "upper bound")
COMPLETE = {"bposd", "bplsd", "belief_find", "relay_bp", "tesseract"}   # end_to_end.py's circuits
H = 2.0               # figure height, inches

DEVICE = {"custom_full": "All-to-all", "real_torino": "Heron", "real_flamingo": "Flamingo",
          "real_flamingo_1_qpu": "Flamingo", "real_flamingo_4_qpus": "Flamingo", "real_flamingo_5_qpus": "Flamingo",
          "real_loon": "Loon", "real_loon_1_qpu": "Loon", "real_loon_3_qpus": "Loon", "real_loon_4_qpus": "Loon",
          "real_loon_5_qpus": "Loon", "real_bicycle": "Bicycle", "real_bicycle_lr": "Bicycle",
          "real_bicycle_2_qpus": "Bicycle", "real_bicycle_lr_2_qpus": "Bicycle", "real_willow": "Willow",
          "real_harvard": "Harvard", "real_infleqtion": "Infleqtion", "real_nsinfleqtion": "Infleqtion",
          "real_apollo": "Apollo", "real_nsapollo": "Apollo", "native": "Native", "native_lr": "Native",
          "custom_grid": "2D grid", "custom_cube": "3D cube"}
# Column order: synthetic, IBM superconducting, Google, neutral atoms, trapped ions, code-native layouts
DEVICE_ORDER = ["All-to-all", "2D grid", "3D cube", "Heron", "Flamingo", "Loon", "Bicycle", "Willow", "Harvard",
                "Infleqtion", "Apollo", "Native"]
FAMILY_SHORT = {"Balanced product cyclic": "Bal. product cyclic", "Lift-connected surface": "Lift-conn. surface",
                "Coprime bivariate bicycle": "Coprime biv. bicycle"}
DECODER_MARKER = {"mwpm": "o", "mwpm_corr": "o", "mwpf": "h", "chromobius": "p", "bposd": "s", "bposd_tuned": "s",
                  "bplsd": "D", "belief_find": "v", "relay_bp": "^", "gari": "<", "gari_pp": ">", "tesseract": "*"}


def measured_table(d):
    """Measured decodes (with a time) of circuits with >= 2 of them, each marked good enough or not"""
    m = d[(d.status == "measured") & (d.ms_per_shot > 0)]
    m = m[m.groupby("circuit_key").decoder.transform("size") >= 2].copy()
    best_high = m.loc[m.groupby("circuit_key").ler.idxmin()].set_index("circuit_key").ler_high
    m["good"] = m.ler_low <= m.circuit_key.map(best_high)
    return m


def panel_a(d, m):
    keys = set(m.circuit_key)
    timeouts = d[(d.status == "timeout") & d.circuit_key.isin(keys)].decoder.value_counts()
    rows, left_out = {}, {}
    for dec, g in m.groupby("decoder"):
        to = int(timeouts.get(dec, 0))
        if len(g) < MIN_DECODES:
            left_out[dec] = {"measured": int(len(g)), "timeouts": to, "good": int(g.good.sum())}
            continue
        ms = g.ms_per_shot
        rows[dec] = {"circuits": int(len(g) + to), "measured": int(len(g)), "timeouts": to,
                     "good": int(g.good.sum()), "good_share": float(g.good.sum() / (len(g) + to)),
                     "good_share_of_measured": float(g.good.mean()),
                     "ms_median": float(ms.median()), "ms_p10": float(ms.quantile(0.1)),
                     "ms_p90": float(ms.quantile(0.9))}
    allm = d[(d.status == "measured") & (d.ms_per_shot > 0)].ms_per_shot
    lo, hi = min(r["ms_p10"] for r in rows.values()), max(r["ms_p90"] for r in rows.values())
    med = [r["ms_median"] for r in rows.values()]
    text = {
        "circuits": len(keys), "left_out": left_out,
        "ms_per_shot_min": float(allm.min()), "ms_per_shot_max": float(allm.max()),
        "orders_of_magnitude_min_to_max": float(np.log10(allm.max() / allm.min())),
        "orders_of_magnitude_p10_fastest_to_p90_slowest": float(np.log10(hi / lo)),
        "orders_of_magnitude_between_medians": float(np.log10(max(med) / min(med))),
        "timeouts_all_circuits": {k: int(v) for k, v in d[d.status == "timeout"].decoder.value_counts().items()},
        "timeouts_these_circuits": {k: int(v) for k, v in timeouts.items()},
        "tesseract_low_statistics_these_circuits": int(((d.status == "low statistics") & (d.decoder == "tesseract")
                                                        & d.circuit_key.isin(keys)).sum()),
    }
    return rows, text


def winners(m):
    """Per circuit: its cheapest good-enough decoder, family and device group"""
    w = m[m.good].sort_values("ms_per_shot").groupby("circuit_key").first()
    return w.assign(device=w.backend.map(DEVICE).fillna(w.backend))


def panel_b(m):
    w = winners(m)
    fams = list(w.family.value_counts().index[:ROWS])
    devs = [c for c in DEVICE_ORDER if c in set(w.device.value_counts().index[:COLS])]
    cells = {}
    for (f, dv), g in w[w.family.isin(fams) & w.device.isin(devs)].groupby(["family", "device"]):
        vc = g.decoder.value_counts()
        cells[f"{f}|{dv}"] = {"circuits": int(len(g)), "winner": vc.index[0], "share": float(vc.iloc[0] / len(g)),
                              "shown": bool(len(g) >= MIN_CELL)}
    shown = {k: c for k, c in cells.items() if c["shown"]}
    per_family = {f: sorted({c["winner"] for k, c in shown.items() if k.split("|")[0] == f}) for f in fams}
    # How often the most common winner of a circuit's family is that circuit's cheapest good-enough decoder
    modal = w.groupby("family").decoder.agg(lambda s: s.value_counts().iloc[0]).sum() / len(w)
    top = w[w.family.isin(fams)]
    modal_top = top.groupby("family").decoder.agg(lambda s: s.value_counts().iloc[0]).sum() / len(top)
    text = {
        "circuits": int(len(w)), "circuits_shown": int(sum(c["circuits"] for c in shown.values())),
        "cells_shown": len(shown), "families_where_winner_changes": int(sum(len(v) > 1 for v in per_family.values())),
        "families": len(fams), "distinct_winners_shown": sorted({c["winner"] for c in shown.values()}),
        "winners_per_family": per_family,
        "cell_share_median": float(np.median([c["share"] for c in shown.values()])),
        "family_modal_winner_share_all_families": float(modal),
        "family_modal_winner_share_shown_families": float(modal_top),
        "winner_counts_all_circuits": {k: int(v) for k, v in w.decoder.value_counts().items()},
    }
    return fams, devs, cells, text


def panel_c(d):
    """end_to_end.json's totals, and the split of each policy's hours into the cheapest accurate decoder's decodes,
    other decodes below threshold and decodes above threshold (end_to_end.replay's accounting, checked against the
    file)"""
    e2e = json.loads((ROOT / "experiments/results/end_to_end.json").read_text())
    pol = e2e["policies"]
    rated = d[d.status.isin(RATED)]
    rated = rated.assign(rate=np.where(rated.errors > 0, rated.ler, rated.ler_high)).dropna(subset=["rate"])
    above = rated.loc[rated.groupby("circuit_key").rate.idxmin()].set_index("circuit_key").rate > ABOVE
    run = d[d.status.isin(RATED + ("timeout",))].copy()
    run["seconds"] = np.where(run.status == "timeout", run.timeout_s, run.ms_per_shot * run.shots / 1000)
    rows = []
    for key, s in run.groupby("circuit_key", sort=False):
        if key not in above.index or not COMPLETE <= set(s.decoder) or s.seconds.isna().any():
            continue
        ab, cost = bool(above[key]), dict(zip(s.decoder, s.seconds))
        good = set()
        mm = s[(s.status == "measured") & (s.ler > 0)]
        if not ab and len(mm):
            best = mm.loc[mm.ler.idxmin()]
            good = set(mm[~(mm.ler_low > best.ler_high)].decoder)
            good |= set(s[(s.status != "timeout") & (s.ler_high <= best.ler_high)].decoder)
        oracle = None if ab else (min(good, key=cost.get) if good else min(cost, key=cost.get))
        rows.append({"above": ab, "everything": sum(cost.values()), "tesseract": cost["tesseract"],
                     "oracle": 0.0 if ab else cost[oracle], "oracle_is_tesseract": oracle == "tesseract"})
    r = pd.DataFrame(rows)
    assert int((~r.above).sum()) == e2e["circuits_below"] and int(r.above.sum()) == e2e["circuits_above"]
    hours = {}
    for name, col in (("Everything", "everything"), ("Always Tesseract", "always tesseract"), ("Oracle", "oracle")):
        p = pol[col]
        c = {"everything": "everything", "always tesseract": "tesseract", "oracle": "oracle"}[col]
        below = r[~r.above]
        assert np.isclose(r[c].sum() / 3600, p["cpu_hours"], rtol=1e-9), (name, r[c].sum() / 3600, p["cpu_hours"])
        assert np.isclose(below[c].sum() / 3600, p["cpu_hours_below"], rtol=1e-9)
        if c == "everything":
            needed = pol["oracle"]["cpu_hours_below"]             # the oracle's decodes are among the sweep's
        elif c == "tesseract":
            needed = below[below.oracle_is_tesseract].tesseract.sum() / 3600
        else:
            needed = p["cpu_hours_below"]
        hours[name] = {"total": p["cpu_hours"], "needed": float(needed),
                       "not_needed_below": float(p["cpu_hours_below"] - needed), "above": p["cpu_hours_above"]}
    sweep = hours["Everything"]["total"]
    text = {
        "circuits": e2e["circuits_below"] + e2e["circuits_above"], "circuits_below": e2e["circuits_below"],
        "circuits_above": e2e["circuits_above"],
        "everything_hours": sweep, "everything_above_share": hours["Everything"]["above"] / sweep,
        "everything_not_needed_share": (sweep - hours["Everything"]["needed"]) / sweep,
        "oracle_share_of_sweep": hours["Oracle"]["total"] / sweep,
        "tesseract_share_of_sweep": hours["Always Tesseract"]["total"] / sweep,
        "tesseract_above_share_of_its_hours": hours["Always Tesseract"]["above"] / hours["Always Tesseract"]["total"],
        "tesseract_good_below": pol["always tesseract"]["good_below"],
        "circuits_where_tesseract_is_cheapest_accurate": int((~r.above & r.oracle_is_tesseract).sum()),
    }
    return hours, text


def cue(ax, x, which):
    ax.text(x, 1.025, {"higher": "Higher is better ↑", "left": "Lower is better ←", "lower": "Lower is better ↓"}[which],
            transform=ax.transAxes, ha="center", va="bottom", fontweight="bold", color=BETTER, fontsize=6)


def inches(fig, x, y, w, h):
    """Axes at (x, y, w, h) in inches"""
    W, Hh = fig.get_size_inches()
    return fig.add_axes([x / W, y / Hh, w / W, h / Hh])


def title(fig, x, letter, text):
    fig.text(x / TEXT, (H - 0.04) / H, f"({letter}) {text}", ha="left", va="top", fontsize=7, fontweight="bold",
             color=INK)


def draw_a(ax, rows, timeouts):
    place = {  # label offsets in points, (dx, dy, ha)
        "mwpm": (0, -6.5, "center"), "mwpm_corr": (0, 6.5, "center"), "chromobius": (0, -6.5, "center"),
        "gari_pp": (-2, 6.5, "center"), "gari": (2, -6.5, "center"), "bposd_tuned": (-2, -6.5, "right"),
        "relay_bp": (3, 5, "left"), "tesseract": (0, 7, "center"), "bposd": (0, 6.5, "center"),
        "bplsd": (5, 0, "left"), "belief_find": (0, -6.5, "center")}
    for dec in [d for d in DECODER_ORDER if d in rows]:
        r = rows[dec]
        y = 100 * r["good_share"]
        ax.plot([r["ms_p10"], r["ms_p90"]], [y, y], color=DECODER_COLOR[dec], lw=0.9, alpha=0.7, zorder=2,
                solid_capstyle="butt")
        ax.scatter(r["ms_median"], y, marker=DECODER_MARKER[dec], s=40 if dec == "tesseract" else 18,
                   color=DECODER_COLOR[dec], edgecolor="black", lw=0.4, zorder=4)
        dx, dy, ha = place[dec]
        name = DECODER_NAME[dec] + (f" ({timeouts} timeouts)" if dec == "tesseract" else "")
        ax.annotate(name, (r["ms_median"], y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=5.8, color=INK2, zorder=3,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85))
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e5)
    ax.set_xticks([1e-4, 1e-2, 1, 1e2, 1e4], ["$10^{-4}$", "$10^{-2}$", "$1$", "$10^{2}$", "$10^{4}$"])
    ax.minorticks_off()
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time per shot (ms, one core; median, 10–90%)")
    ax.set_ylabel("Circuits decoded accurately (%)")
    cue(ax, 0.27, "higher")
    cue(ax, 0.75, "left")


LEGEND_B_X = -0.6    # (b)'s legend starts over the row labels, clear of (c)


def draw_b(fig, ax, fams, devs, cells):
    gap = 0.06   # white gap around each cell (cells as vector rectangles: no resampling bleed)
    for i, f in enumerate(fams):
        for j, dv in enumerate(devs):
            c = cells.get(f"{f}|{dv}")
            if not c or not c["shown"]:
                continue
            rgb = to_rgb(DECODER_COLOR[c["winner"]])
            ax.add_patch(Rectangle((j - 0.5 + gap, i - 0.5 + gap), 1 - 2 * gap, 1 - 2 * gap, facecolor=rgb,
                                   edgecolor="none", lw=0))
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, f"{100 * c['share']:.0f}", ha="center", va="center", fontsize=5,
                    color="white" if lum < 0.5 else INK)
    ax.set_xlim(-0.5, len(devs) - 0.5)
    ax.set_ylim(len(fams) - 0.5, -0.5)
    ax.set_xticks(range(len(devs)), devs, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(fams)), [FAMILY_SHORT.get(f, f) for f in fams])
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    shown = [d for d in DECODER_ORDER if d in {c["winner"] for c in cells.values() if c["shown"]}]
    handles = [Patch(facecolor=DECODER_COLOR[d], edgecolor="black", lw=0.4, label=DECODER_NAME[d]) for d in shown]
    ax.legend(handles=handles, ncol=3, loc="lower left", bbox_to_anchor=(LEGEND_B_X, 1.04), fontsize=6,
              handlelength=1.0, handleheight=0.8, handletextpad=0.4, columnspacing=0.9, labelspacing=0.25,
              borderaxespad=0, borderpad=0)


def draw_c(ax, hours):
    names = ["Everything", "Always Tesseract", "Oracle"]
    parts = [("needed", "Cheapest accurate", dict(color="#52514e", hatch="")),
             ("not_needed_below", "Others, below thr.", dict(color="#d3d2cc", hatch="")),
             ("above", "Above threshold", dict(color="white", hatch="//////"))]
    x = np.arange(len(names))
    for i, n in enumerate(names):
        h, bottom = hours[n], 0.0
        for key, _, st in parts:
            v = h[key] / 1000
            if v <= 0:
                continue
            ax.bar(i, v, bottom=bottom, width=0.56, color=st["color"], hatch=st["hatch"], edgecolor=INK2, lw=0.5,
                   zorder=2)
            share = h[key] / h["total"]
            if v > 1.2 and share < 0.999:
                dark = st["color"] == "#52514e"
                ax.text(i, bottom + v / 2, f"{100 * share:.0f}%", ha="center", va="center", fontsize=6,
                        color="white" if dark else INK, zorder=3,
                        bbox=None if dark or not st["hatch"] else dict(facecolor="white", edgecolor="none", pad=0.6))
            bottom += v
        ax.text(i, bottom + 0.35, f"{h['total'] / 1000:.1f}k h", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x, ["Everything", "Always\nTesseract", "Oracle"])
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, 23)
    ax.set_yticks([0, 5, 10, 15, 20], ["0", "5k", "10k", "15k", "20k"])
    ax.set_ylabel("CPU-hours")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    handles = [Patch(facecolor=st["color"], hatch=st["hatch"], edgecolor=INK2, lw=0.5, label=lab)
               for _, lab, st in parts]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.97), fontsize=6, handlelength=1.2,
              handleheight=0.9, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.1, borderpad=0)
    cue(ax, 0.5, "lower")


def main():
    apply()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold"})   # tick exponents in the text font
    d = pd.read_csv(ROOT / "data/dataset.csv", low_memory=False)
    m = measured_table(d)
    rows_a, text_a = panel_a(d, m)
    fams, devs, cells, text_b = panel_b(m)
    hours, text_c = panel_c(d)

    fig = plt.figure(figsize=(TEXT, H))
    top, bottom = 1.62, 0.36
    ax_a = inches(fig, 0.40, bottom, 1.95, top - bottom)
    ax_b = inches(fig, 3.42, 0.47, 1.46, 1.44 - 0.47)
    ax_c = inches(fig, 5.45, 0.33, 1.52, top - 0.33)
    draw_a(ax_a, rows_a, text_a["timeouts_these_circuits"].get("tesseract", 0))
    draw_b(fig, ax_b, fams, devs, cells)
    draw_c(ax_c, hours)
    title(fig, 0.02, "a", "No decoder wins everywhere")
    title(fig, 2.50, "b", "The winner depends on the circuit")
    title(fig, 5.05, "c", "Most sweep hours are wasted")
    save(fig, "fig2_motivation")

    out = {"a": {"decoders": rows_a, "text": text_a},
           "b": {"families": fams, "devices": devs, "min_cell": MIN_CELL, "cells": cells, "text": text_b},
           "c": {"hours": hours, "text": text_c}}
    (OUT / "fig2_motivation.json").write_text(json.dumps(out, indent=1))
    for dec in [x for x in DECODER_ORDER if x in rows_a]:
        r = rows_a[dec]
        print(f"{DECODER_NAME[dec]:12s} {100 * r['good_share']:5.1f}% of {r['circuits']:5d} (timeouts {r['timeouts']:3d})"
              f"  median {r['ms_median']:.3g} ms  [{r['ms_p10']:.3g}, {r['ms_p90']:.3g}]")
    print(json.dumps({"a": text_a, "b": {k: v for k, v in text_b.items() if k != 'winners_per_family'}, "c": text_c},
                     indent=1))


if __name__ == "__main__":
    main()
