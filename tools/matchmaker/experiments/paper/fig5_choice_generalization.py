"""Figure 5 of the Matchmaker paper (RQ2 + RQ3): decoder choice per code family, held-out groups, extrapolation.

(a) RQ2: on the complete set of Figure 1 (circuits on which BP-OSD, BP-LSD, BeliefFind, Relay-BP and Tesseract were
    all measured), per code family (the families with the most circuits, plus all circuits): the share of circuits on
    which each policy's decoder is good enough, and its median decode time relative to the cheapest good-enough
    decoder. Circuits, the good-enough rule, the time metric and the fixed policies (incl. Family's best) come from
    fig1_motivation.py; Matchmaker's per-circuit choices are qec_matchmaker.recommend.recommend() on the cached
    held-out predictions (10-fold GroupKFold over codes, experiments/cache/cv_code_<digest>.pkl), with the TIE below
    (None: the package default, as reports/metrics.json since the retrain).
    The complete-set totals are checked against reports/metrics.json.
(b) RQ3: held out by code / family / device / noise model (experiments/GENERALIZATION.md, an older 1,810-circuit
    table, cross-checked against experiments/generalization/metrics_*.json) and logical operations predicted from
    memory circuits only, with its own held-out-code baseline (experiments/OPERATIONS.md, current table,
    cross-checked against experiments/operations/metrics_operations.json).
(c) RQ3: best-LER median error with and without the scaling laws (experiments/EXTRAPOLATION.md, older table,
    cross-checked against experiments/extrapolation/metrics_*.json).

Every number is parsed from those files (nothing is hard-coded) and written to fig5_choice_generalization.json.

    cd tools/matchmaker && <python with pandas 3> experiments/paper/fig5_choice_generalization.py
    (the prediction cache is a pandas-3 pickle)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # tools/matchmaker
sys.path[:0] = [str(HERE), str(ROOT)]

import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402
from matplotlib.patches import Patch                     # noqa: E402

from _style import (apply, TEXT, MATCHMAKER, MATCHMAKER_LIGHT, BASELINE, DECODER_COLOR, INK, INK2, MUTED,  # noqa: E402
                    better, panel_title, save)
from fig1_motivation import table, family_table          # noqa: E402

TIE = None  # the package default (qec_matchmaker.recommend.TIE, 1.1 since the retrain)
FAMILIES = 8                                             # the families with the most circuits in the complete set
NAME = "fig5_choice_generalization"
EXP = ROOT / "experiments"

FAMILY_SHORT = {"Balanced product cyclic": "BPC", "Lift-connected surface": "LCS", "Bivariate bicycle": "BB",
                "Coprime bivariate bicycle": "Coprime BB",
                "Trivariate bicycle": "TB", "Hyperbolic Floquet": "Hyp. Floquet", "Generalized bicycle": "GB"}
# (key, label, color, marker): Matchmaker in blue, baselines in their decoder's color or grey
POLICIES = [("accurate", "Matchmaker (accurate)", MATCHMAKER, "o"),
            ("cheapest", "Matchmaker (cheapest)", MATCHMAKER_LIGHT, "s"),
            ("family", "Family's best", BASELINE, "D"),
            ("tuned", "Always tuned BP-OSD", DECODER_COLOR["bposd_tuned"], "^"),
            ("tesseract", "Always Tesseract", DECODER_COLOR["tesseract"], "v")]


# ---------------------------------------------------------------------------------------------------------------
# (a) decoder choice per family

def predictions(df):
    """The held-out predictions cached by scripts/make_figures.py for this dataset (10 folds over codes)"""
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]
    path = EXP / "cache" / f"cv_code_{digest}.pkl"
    if not path.exists():
        raise SystemExit(f"no cached predictions for this dataset ({path.name}); run scripts/make_figures.py first")
    return pd.read_pickle(path), path.name


def choices():
    """Per circuit of the complete set and policy: the chosen decoder, whether it fell back to BP-OSD (not measured),
    good enough, time over the cheapest good-enough decoder"""
    from qec_matchmaker.dataset import load_dataset
    from qec_matchmaker.recommend import recommend

    m, _ = table()
    df, _ = load_dataset(str(ROOT / "data"))
    pred, cache = predictions(df)
    keys = m.circuit_key.unique()
    assert set(keys) <= set(pred.circuit_key)
    predicted = dict(tuple(pred[pred.circuit_key.isin(set(keys))].groupby("circuit_key", sort=False)))
    kw = {} if TIE is None else {"tie": TIE}
    family_best = family_table(m)
    rows = m.set_index(["circuit_key", "decoder"])
    family = m.groupby("circuit_key").family.first()
    out = []
    for k in keys:
        chosen = {"accurate": recommend(predicted[k], "accurate", **kw).decoder,
                  "cheapest": recommend(predicted[k], "cheapest", **kw).decoder,
                  "family": family_best[k], "tuned": "bposd_tuned", "tesseract": "tesseract"}
        for policy, dec in chosen.items():
            fallback = (k, dec) not in rows.index          # bposd is measured on every circuit of the complete set
            r = rows.loc[(k, "bposd" if fallback else dec)]
            out.append({"circuit_key": k, "family": family[k], "policy": policy, "chosen": dec, "fallback": fallback,
                        "good": bool(r.good), "time": float(r.time)})
    cheapest = m[m.good].sort_values("ms_per_shot").groupby("circuit_key").decoder.first()
    return pd.DataFrame(out), cheapest, m.code.nunique(), cache


def per_family(o, cheapest):
    counts = o[o.policy == "accurate"].family.value_counts()
    top = list(counts.index[:FAMILIES])
    groups = [("All", o)] + [(f, o[o.family == f]) for f in top]
    res = {}
    for name, s in groups:
        keys = s.circuit_key.unique()
        res[name] = {"circuits": int(len(keys)),
                     "cheapest_accurate_decoder": {str(d): int(n) for d, n in
                                                   cheapest.reindex(keys).value_counts().items()},
                     "policies": {}}
        for policy, label, *_ in POLICIES:
            p = s[s.policy == policy]
            res[name]["policies"][label] = {
                "good_enough": float(p.good.mean()), "median_time_vs_cheapest_good": float(p.time.median()),
                "fallbacks": int(p.fallback.sum()),
                "chosen": {str(d): int(n) for d, n in p.chosen.value_counts().items()}}
    return res


def check_totals(res, n_codes):
    """The complete-set totals must reproduce reports/metrics.json (Matchmaker) and fig1_motivation.json (baselines)"""
    rec = json.loads((ROOT / "reports/metrics.json").read_text())["recommendation"]["complete"]
    fig1 = json.loads((HERE / "fig1_motivation.json").read_text())
    allp = res["All"]["policies"]
    checks = {}
    assert rec["circuits"] == res["All"]["circuits"] == fig1["circuits"] and fig1["codes"] == n_codes
    for obj in ("accurate", "cheapest"):
        ref, got = rec["policies"][f"recommend, {obj}"], allp[f"Matchmaker ({obj})"]
        checks[f"Matchmaker ({obj})"] = {
            "reports/metrics.json": [ref["good_enough"], ref["median_time_vs_cheapest_good"], ref["fallbacks"]],
            "here": [got["good_enough"], got["median_time_vs_cheapest_good"], got["fallbacks"]]}
    for label in ("Family's best", "Always tuned BP-OSD", "Always Tesseract"):
        ref, got = fig1["points"][label], allp[label]
        checks[label] = {"fig1_motivation.json": [ref["good_enough"], ref["median_time_vs_cheapest_good"]],
                         "here": [got["good_enough"], got["median_time_vs_cheapest_good"]]}
    for label, c in checks.items():
        ref = next(v for k, v in c.items() if k != "here")
        match = all(abs(a - b) < 1e-9 for a, b in zip(ref, c["here"]))
        c["match"] = match
        assert match, (label, c)
    return checks


# ---------------------------------------------------------------------------------------------------------------
# (b), (c): numbers parsed from the experiments' markdown, cross-checked against their metrics JSONs

def md_table(path, header):
    """Rows (lists of cells, markup stripped) of the first markdown table whose header row contains `header`;
    an empty first cell repeats the one above"""
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("|") and header in l)
    rows, last = [], ""
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [re.sub(r"\*\*|`", "", c).strip() for c in line.strip().strip("|").split("|")]
        if not cells[0]:
            cells[0] = last
        last = cells[0]
        rows.append(cells)
    return rows


def nums(cell):
    """'95%' -> [0.95]; '0.09 / 0.50' -> [0.09, 0.5]; '98% (91%)' -> [0.98, 0.91]; '88% -> 88%' -> [0.88, 0.88]"""
    return [float(v) / (100 if pct else 1) for v, pct in re.findall(r"(\d+(?:\.\d+)?)(%?)", cell)]


def close(a, b, digits):
    return abs(round(a, digits) - b) < 1e-9


def generalization():
    md = EXP / "GENERALIZATION.md"
    rows = {r[0]: r for r in md_table(md, "| held out | folds |")}
    out = {}
    names = {"code (baseline)": ("code", None), "code family": ("family", "family"), "device": ("device", "backend"),
             "noise model": ("noise model", "error_type")}
    for row, (label, js) in names.items():
        r = rows[row]
        ler = nums(r[3])
        out[label] = {"table": "older", "source": "experiments/GENERALIZATION.md", "folds": int(r[1]),
                      "regime_correct": nums(r[2])[0], "ler_median_error": ler[0], "ler_p90_error": ler[1],
                      "time_within_3x": nums(r[5])[0], "choice_accurate_good_enough": nums(r[7])[0],
                      "choice_cheapest_good_enough": nums(r[7])[1]}
        if js:       # cross-check the markdown against the report folder
            j = json.loads((EXP / f"generalization/metrics_{js}.json").read_text())
            o = out[label]
            assert j["dataset"]["circuits"] == 1810
            assert close(j["regime"]["accuracy"], o["regime_correct"], 2)
            assert close(j["ler"]["median_abs_log10_error"], o["ler_median_error"], 2)
            assert close(j["time"]["decoders"]["all"]["within_3x"], o["time_within_3x"], 2)
            assert close(j["recommendation"]["policies"]["recommend, accurate"]["good_enough"],
                         o["choice_accurate_good_enough"], 2)
            o["cross_checked"] = f"experiments/generalization/metrics_{js}.json"
    return out


def operations():
    md = EXP / "OPERATIONS.md"
    rows = {r[0]: r for r in md_table(md, "| | regime correct (recall) |")}
    out = {}
    for row, label in (("held-out codes (baseline)", "code (current)"), ("operations, from memory only", "operations")):
        r = rows[row]
        ler = nums(r[2])
        out[label] = {"table": "current", "source": "experiments/OPERATIONS.md", "regime_correct": nums(r[1])[0],
                      "regime_recall": nums(r[1])[1], "ler_median_error": ler[0], "ler_p90_error": ler[1],
                      "time_within_3x": nums(r[4])[0], "choice_accurate_good_enough": nums(r[5])[0],
                      "choice_cheapest_good_enough": nums(r[5])[1]}
    j = json.loads((EXP / "operations/metrics_operations.json").read_text())
    o = out["operations"]
    assert j["setup"]["circuits"] == 580
    assert close(j["regime"]["accuracy"], o["regime_correct"], 2)
    assert close(j["ler"]["median_abs_log10_error"], o["ler_median_error"], 2)
    assert close(j["time"]["decoders"]["all"]["within_3x"], o["time_within_3x"], 2)
    assert close(j["recommendation"]["policies"]["recommend, accurate"]["good_enough"],
                 o["choice_accurate_good_enough"], 2)
    o["cross_checked"] = "experiments/operations/metrics_operations.json"
    return out


def extrapolation():
    md = EXP / "EXTRAPOLATION.md"
    main = md_table(md, "| split | model | LER median / p90 error |")
    out = {}
    names = {"held-out codes (reports/)": ("held-out codes", None), "largest 20%": ("largest 20%", "largest"),
             "quietest 20%": ("quietest 20%", "quietest"), "next distance": ("next distance", "next_distance")}
    for split, model, ler, *_ in main:
        label, js = names[split]
        key = "laws" if model.startswith("laws") else "trees"
        out.setdefault(label, {"source": "experiments/EXTRAPOLATION.md (main table, calibrated)"})[key] = nums(ler)[0]
        if js:
            suffix = "" if key == "laws" else "_no_laws"
            j = json.loads((EXP / f"extrapolation/metrics_{js}{suffix}.json").read_text())
            assert close(j["ler"]["median_abs_log10_error"], nums(ler)[0], 2), (split, model)
            out[label]["cross_checked"] = f"experiments/extrapolation/metrics_{js}{{,_no_laws}}.json"
    apollo = next(r for r in md_table(md, "| held out | trees: LER median / p90 |") if r[0].startswith("Apollo"))
    out["Apollo held out"] = {"source": "experiments/EXTRAPOLATION.md (leave-one-device-out, uncalibrated)",
                              "circuits": int(re.search(r"(\d+) circuits", apollo[0]).group(1)),
                              "trees": nums(apollo[1])[0], "laws": nums(apollo[2])[0]}
    ext = {r[0]: r for r in md_table(md, "| model | LER median / p90 error | time within 3x |")}
    out["external circuits"] = {"source": "experiments/EXTRAPOLATION.md (circuits from EXTERNAL.md)",
                                "trees": nums(ext["trees"][1])[0], "laws": nums(ext["laws"][1])[0]}
    return out


# ---------------------------------------------------------------------------------------------------------------
# drawing

def pct(v):
    return f"{100 * v:.0f}%"


def times(v):
    return f"{v:.1f}×" if v < 10 else f"{v:.0f}×"


def inch(fig, x, y, w, h):
    """An axes placed in inches from the figure's lower left corner"""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def draw_choice(ax_g, ax_t, fams):
    names = list(fams)
    ypos = {f: len(names) - 1 - i for i, f in enumerate(names)}
    dodge = np.linspace(0.3, -0.3, len(POLICIES))
    for (policy, label, color, marker), dy in zip(POLICIES, dodge):
        mm = policy in ("accurate", "cheapest")
        kw = dict(s=12 if mm else 9, marker=marker, color=color, edgecolor="black", lw=0.4, zorder=4 if mm else 3)
        g = [100 * fams[f]["policies"][label]["good_enough"] for f in names]
        t = [fams[f]["policies"][label]["median_time_vs_cheapest_good"] for f in names]
        y = [ypos[f] + dy for f in names]
        ax_g.scatter(g, y, **kw)
        ax_t.scatter(t, y, **kw)
    for ax in (ax_g, ax_t):
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks([ypos[f] for f in names])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, pad=2)
        for f in names[2:]:
            ax.axhline(ypos[f] + 0.5, color="#eeeeee", lw=0.5, zorder=1)
        ax.axhline(ypos[names[0]] - 0.5, color=MUTED, lw=0.6, zorder=1)
    ax_g.set_yticklabels([f"All ({fams['All']['circuits']:,})"] + [FAMILY_SHORT.get(f, f) for f in names[1:]])
    ax_g.get_yticklabels()[0].set_fontweight("bold")
    ax_t.set_yticklabels([])
    ax_g.set_xlim(37, 105)
    ax_g.set_xticks([40, 60, 80, 100])
    ax_g.set_xlabel("Good enough (%)")
    ax_t.set_xscale("log")
    ax_t.set_xlim(0.55, 2500)
    ax_t.set_xticks([1, 10, 100, 1000], ["1×", "10×", "100×", "1000×"])
    ax_t.minorticks_off()
    ax_t.set_xlabel("Time vs. cheapest accurate")
    ax_g.xaxis.label.set_x(0.42)
    ax_t.xaxis.label.set_x(0.56)
    better(ax_g, "right")
    better(ax_t, "left")


METRICS = [("regime_correct", "Regime correct", MATCHMAKER, ""),
           ("time_within_3x", "Time within 3×", MATCHMAKER_LIGHT, "////"),
           ("choice_accurate_good_enough", "Choice good enough", "#e3eefc", "\\\\\\\\")]


def draw_groups(ax, gen, ops):
    groups = [("code", gen["code"]), ("family", gen["family"]), ("device", gen["device"]),
              ("noise", gen["noise model"]), ("code", ops["code (current)"]), ("operation", ops["operations"])]
    x = np.array([0, 1, 2, 3, 4.45, 5.6])
    w = 0.27
    for j, (key, label, color, hatch) in enumerate(METRICS):
        ax.bar(x + (j - 1) * w, [100 * g[key] for _, g in groups], w, color=color, hatch=hatch, edgecolor="black",
               lw=0.4, label=label, zorder=3)
    for xi, (_, g) in zip(x, groups):
        ax.text(xi, 100.5, f"{g['ler_median_error']:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK,
                style="italic")
    sep = (x[3] + x[4]) / 2
    ax.axvline(sep, color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.text((x[0] + x[3]) / 2, 107.5, "older table (1,810 circuits)", ha="center", va="bottom", fontsize=5.5,
            color=INK2)
    ax.text((x[4] + x[5]) / 2, 107.5, "current (5,624)", ha="center", va="bottom", fontsize=5.5, color=INK2)
    ax.set_xticks(x, [n for n, _ in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 6.1)
    ax.set_ylim(50, 113)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylabel("Held-out share (%)")
    ax.grid(axis="x", visible=False)
    better(ax, "higher")
    return groups


EXTRAPOLATION = [("held-out codes", "Held-out codes"), ("largest 20%", "Largest 20%"), ("quietest 20%", "Quietest 20%"),
                 ("next distance", "Next distance"), ("Apollo held out", "Apollo held out"),
                 ("external circuits", "External")]


def draw_extrapolation(ax, ext):
    y = np.arange(len(EXTRAPOLATION))[::-1].astype(float)
    h = 0.36
    trees = [ext[k]["trees"] for k, _ in EXTRAPOLATION]
    laws = [ext[k]["laws"] for k, _ in EXTRAPOLATION]
    ax.barh(y + h / 2, trees, h, color="#e9e8e3", hatch="////", edgecolor="black", lw=0.4, label="Trees alone",
            zorder=3)
    ax.barh(y - h / 2, laws, h, color=MATCHMAKER, edgecolor="black", lw=0.4, label="Scaling laws + trees", zorder=3)
    for yi, v in zip(y + h / 2, trees):
        ax.text(v + 0.03, yi, f"{v:.2f}", ha="left", va="center", fontsize=5.5, color=INK2)
    for yi, v in zip(y - h / 2, laws):
        ax.text(v + 0.03, yi, f"{v:.2f}", ha="left", va="center", fontsize=5.5, color=INK)
    ax.set_yticks(y, [n for _, n in EXTRAPOLATION])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(EXTRAPOLATION) - 0.4)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Best-LER median error (decades)")
    ax.grid(axis="y", visible=False)
    ax.text(0.98, 0.03, "older table\n(1,810 circuits)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.5, color=INK2)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.4, handletextpad=0.3, borderaxespad=0.2,
              labelspacing=0.3)
    better(ax, "left")


def draw(fams, gen, ops, ext):
    apply()
    fig = plt.figure(figsize=(TEXT, 2.2))
    y0, h = 0.6, 1.3                                    # axes bottom and height, inches
    ax_g = inch(fig, 0.74, y0, 0.8, h)
    ax_t = inch(fig, 1.62, y0, 0.94, h)
    ax_b = inch(fig, 2.94, y0, 1.74, h)
    ax_c = inch(fig, 5.36, y0, 1.56, h)
    draw_choice(ax_g, ax_t, fams)
    draw_groups(ax_b, gen, ops)
    draw_extrapolation(ax_c, ext)
    panel_title(ax_g, "a", "Decoder choice per code family")
    ax_g.title.set_x(-0.8)
    panel_title(ax_b, "b", "Held out by group")
    ax_b.title.set_x(-0.2)
    panel_title(ax_c, "c", "Extrapolation with scaling laws")
    ax_c.title.set_x(-0.47)

    handles = [Line2D([], [], ls="", marker=mk, markersize=3.6, markerfacecolor=c, markeredgecolor="black",
                      markeredgewidth=0.4, label=label) for _, label, c, mk in POLICIES]
    W, H = fig.get_size_inches()
    legend = dict(loc="upper left", handletextpad=0.3, borderaxespad=0, frameon=False, labelspacing=0.35)
    fig.legend(handles=handles, ncol=3, bbox_to_anchor=(0.03 / W, 0.27 / H), columnspacing=0.5, handlelength=1.0,
               **legend)
    ler = Line2D([], [], ls="", marker=r"$\it{0.1}$", markersize=7, color=INK, label="Best-LER error (decades)")
    bars = [Patch(facecolor=c, hatch=hh, edgecolor="black", lw=0.4, label=label) for _, label, c, hh in METRICS]
    fig.legend(handles=bars + [ler], ncol=2, bbox_to_anchor=(3.0 / W, 0.27 / H), columnspacing=0.7,
               handlelength=1.4, **legend)
    save(fig, NAME)


def main():
    o, cheapest, n_codes, cache = choices()
    fams = per_family(o, cheapest)
    checks = check_totals(fams, n_codes)
    gen, ops, ext = generalization(), operations(), extrapolation()
    for name, c in checks.items():
        print(f"{name:24s} reference {c[next(k for k in c if k not in ('here', 'match'))]}  here {c['here']}  "
              f"match {c['match']}")
    draw(fams, gen, ops, ext)
    data = {
        "tie": TIE, "prediction_cache": f"experiments/cache/{cache}",
        "a_choice_per_family": {
            "set": "complete set of fig1_motivation.py (BP-OSD, BP-LSD, BeliefFind, Relay-BP, Tesseract measured)",
            "codes": n_codes, "metric": "good_enough: share of circuits whose chosen decoder's ler_low <= best "
            "decoder's ler_high; median_time_vs_cheapest_good: median over circuits of the chosen decoder's ms per "
            "shot over the cheapest good-enough decoder's; a choice not measured falls back to BP-OSD",
            "families": fams, "reproduction": checks},
        "b_held_out_groups": {"note": "GENERALIZATION.md groups use an older 1,810-circuit table (ECCentric "
                              "1649beb); OPERATIONS.md uses the current 5,624-circuit table with its own baseline",
                              "generalization": gen, "operations": ops},
        "c_extrapolation": {"note": "older 1,810-circuit table; best-LER median |log10| error in decades; trees "
                            "alone = evaluate --no-laws", "splits": ext},
    }
    (HERE / f"{NAME}.json").write_text(json.dumps(data, indent=1))
    for f, v in fams.items():
        print(f"{f:28s} {v['circuits']:5d} " + "  ".join(
            f"{pct(p['good_enough']):>4s} {times(p['median_time_vs_cheapest_good']):>6s}" for p in v["policies"].values()))


if __name__ == "__main__":
    main()
