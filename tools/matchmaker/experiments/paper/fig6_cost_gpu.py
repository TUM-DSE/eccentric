"""Figure 6 of the Matchmaker paper (RQ4 + RQ5): a benchmark campaign end to end, the live run, and a GPU.

(a) RQ4: ECCentric's sweep replayed on its own measurements (experiments/end_to_end.py, END_TO_END.md;
    results/end_to_end.json): 3,146 circuits on which BP-OSD, BP-LSD, BeliefFind, Relay-BP and Tesseract all ran.
    Per policy, the CPU-hours its decodes took in the sweep (x) against the share of below-threshold circuits on
    which its decoder is good enough (y). Matchmaker's points use held-out predictions (every circuit's code unseen).
(b) RQ4: the pilot runtime run live on 300 of those circuits (LIVE.md; results/live_vs_simulated.csv, cheapest
    objective): per circuit decoded both live and in the simulated replay, the ratio of their decode times (live_s /
    sim_s), as a CDF; the CPU-hour totals are over all 300 circuits.
(c) RQ5: with a GPU (experiments/gpu/README.md; experiments/gpu_decisions.py, results/gpu_decisions.json): for each
    of the 5,624 training circuits, the packaged model's recommendation without and with gpu=True, for the accurate
    and cheapest objectives; the CDF, over the circuits that move to a GPU decoder, of the predicted time per shot of
    the CPU choice over the GPU choice. results/gpu_decisions.json has only summary statistics, so the per-circuit
    values are recomputed here exactly as gpu_decisions.py does and cached in fig6_gpu_per_circuit.csv.gz; the
    summary is checked against gpu_decisions.json.

The recomputation uses the committed package and model (`--rev`, default HEAD, extracted with git archive, so the
working tree's uncommitted changes do not apply) and the TIE below (None: the package default, as
gpu_decisions.py). It reproduces gpu_decisions.json exactly under NumPy 2.4 / pandas 3.1 / scikit-learn 1.9.1
(NumPy 1.26 / pandas 2.2 move ~2% of the time predictions by up to 0.14 decades, which shifted the pre-retrain
cheapest median from 433x to 435x). Plotting needs only matplotlib and pandas.

    python experiments/paper/fig6_cost_gpu.py                   # plot (recomputes the GPU cache if it is missing)
    python experiments/paper/fig6_cost_gpu.py --recompute-gpu   # needs the package's dependencies (scikit-learn)
"""
import argparse
import inspect
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # tools/matchmaker
REPO = ROOT.parents[1]                                   # the eccentric repo
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402

from _style import (apply, TEXT, MATCHMAKER, MATCHMAKER_LIGHT, BASELINE, ORACLE, DECODER_COLOR, INK, INK2,  # noqa: E402
                    MUTED, BETTER, better, panel_title, save)

TIE = None  # the package default (qec_matchmaker.recommend.TIE, 1.1 since the retrain)
NAME = "fig6_cost_gpu"
RESULTS = ROOT / "experiments/results"
GPU_CACHE = HERE / "fig6_gpu_per_circuit.csv.gz"

# (key in end_to_end.json, label, color, marker)
POLICIES = [
    ("everything", "Everything", BASELINE, "H"),
    ("always belief_find", "Always BeliefFind", DECODER_COLOR["belief_find"], "d"),
    ("always bplsd", "Always BP-LSD", DECODER_COLOR["bplsd"], ">"),
    ("always bposd", "Always BP-OSD", DECODER_COLOR["bposd"], "^"),
    ("always relay_bp", "Always Relay-BP", DECODER_COLOR["relay_bp"], "<"),
    ("always tesseract", "Always Tesseract", DECODER_COLOR["tesseract"], "v"),
    ("matchmaker, accurate", "Matchmaker (accurate)", MATCHMAKER, "o"),
    ("matchmaker, cheapest", "Matchmaker (cheapest)", MATCHMAKER_LIGHT, "s"),
    ("matchmaker + pilot, accurate", "+ pilot (accurate)", MATCHMAKER, "P"),
    ("matchmaker + pilot, cheapest", "+ pilot (cheapest)", MATCHMAKER_LIGHT, "X"),
    ("oracle", "Oracle", ORACLE, "*"),
]


# ---------------------------------------------------------------------------------------------------------------
# data

def end_to_end():
    e = json.loads((RESULTS / "end_to_end.json").read_text())
    pol = e["policies"]
    out = {"circuits_below": e["circuits_below"], "circuits_above": e["circuits_above"],
           "scored_below": pol["everything"]["scored_below"], "policies": {}}
    for key, label, *_ in POLICIES:
        p = pol[key]
        out["policies"][key] = {"label": label, "cpu_hours": p["cpu_hours"],
                                "cpu_hours_share_of_everything": p["cpu_hours"] / pol["everything"]["cpu_hours"],
                                "good_enough_below": p["good_below"], "cpu_hours_above": p["cpu_hours_above"],
                                "above_threshold_not_decoded": p["skipped_above"],
                                "below_threshold_not_decoded": p["skipped_below"],
                                "useful_not_decoded": p["skipped_useful"]}
    return out


def live():
    d = pd.read_csv(RESULTS / "live_vs_simulated.csv")
    both = d[(d.live_status == "decoded") & (d.sim_status == "decoded")]
    ratio = (both.live_s / both.sim_s).to_numpy(float)
    q = np.quantile(ratio, [0.1, 0.25, 0.5, 0.75, 0.9])
    above = d[d.above.astype(bool)]
    caught = lambda s: int(s.isin(["skipped", "above"]).sum())   # noqa: E731
    scored = d.good_live.dropna().astype(bool)
    return {
        "circuits": len(d), "circuits_above": len(above),
        "decoded_in_both": len(both),
        "ratio": ratio,
        "ratio_quantiles_p10_p25_p50_p75_p90": [float(v) for v in q],
        "ratio_below_1": float((ratio < 1).mean()),
        "ratio_shown_range_clipped": {"below_0.1": int((ratio < 0.1).sum()), "above_10": int((ratio > 10).sum())},
        "cpu_hours_live": float(d.live_s.sum() / 3600), "cpu_hours_simulated": float(d.sim_s.sum() / 3600),
        "cpu_hours_decoded_in_both_live": float(both.live_s.sum() / 3600),
        "cpu_hours_decoded_in_both_simulated": float(both.sim_s.sum() / 3600),
        "same_outcome": int((d.live_status == d.sim_status).sum()),
        "same_decoder_where_both_decoded": int((both.live_dec == both.sim_dec).sum()),
        "good_enough_live": [int(scored.sum()), int(len(scored))],
        "above_caught_live": [caught(above.live_status), len(above)],
        "above_caught_simulated": [caught(above.sim_status), len(above)],
    }


def _package(rev, tmp):
    """Extract the package (code and model) of tools/matchmaker at a git revision into tmp (data/dataset.csv is
    not tracked: it comes from the working tree, as in gpu_decisions.py)"""
    tar = subprocess.run(["git", "-C", str(REPO), "archive", rev, "tools/matchmaker/qec_matchmaker"],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(tmp)                                # our own repository's archive
    return Path(tmp) / "tools/matchmaker"


def recompute_gpu(rev):
    """Per circuit and objective: the recommended decoder and its predicted ms per shot without and with a GPU,
    exactly as experiments/gpu_decisions.py (one groupby instead of a filter per circuit)"""
    with tempfile.TemporaryDirectory() as tmp:
        root = _package(rev, tmp) if rev else ROOT
        sys.path.insert(0, str(root))
        from qec_matchmaker.dataset import load_dataset
        from qec_matchmaker.models import ModelBundle, circuit_features
        from qec_matchmaker.recommend import recommend
        df, _ = load_dataset(str(ROOT / "data"))
        bundle = ModelBundle.load(str(root / "qec_matchmaker/model"))
        feats = circuit_features(df).reset_index()
        pred = {gpu: dict(tuple(bundle.predict(feats, gpu=gpu).groupby("circuit_key", sort=False)))
                for gpu in (False, True)}
    kw = {"tie": TIE} if TIE is not None and "tie" in inspect.signature(recommend).parameters else {}
    rows = []
    for objective in ("accurate", "cheapest"):
        for key in feats.circuit_key:
            r = {"objective": objective, "circuit_key": key}
            for gpu, tag in ((False, "cpu"), (True, "gpu")):
                p = pred[gpu][key]
                choice = recommend(p, objective=objective, **kw)
                if choice.decoder is None:
                    break
                row = p[p.decoder == choice.decoder].iloc[0]
                r.update({f"{tag}_decoder": choice.decoder, f"{tag}_ms": float(row.ms_q50),
                          f"{tag}_device": row.device})
            else:
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(GPU_CACHE, index=False)
    return out


def gpu(per_circuit):
    """Summary in gpu_decisions.json's terms (moved = the with-GPU choice runs on the GPU), plus the CDF values"""
    ref = json.loads((RESULTS / "gpu_decisions.json").read_text())
    out = {}
    for objective, o in per_circuit.groupby("objective", sort=False):
        moved = o[o.gpu_device == "gpu"]
        ratio = np.sort((moved.cpu_ms / moved.gpu_ms).to_numpy(float))
        same = int((moved.gpu_decoder.str.removesuffix("_gpu") == moved.cpu_decoder).sum())
        s = {"circuits": len(o), "moved_to_gpu": len(moved), "moved_share": len(moved) / len(o),
             "same_algorithm_on_the_gpu": same,
             "gpu_choices": moved.gpu_decoder.value_counts().sort_index().to_dict(),
             "cpu_choices_kept": o[o.gpu_device != "gpu"].gpu_decoder.value_counts().sort_index().to_dict(),
             "cpu_choice_of_moved": moved.cpu_decoder.value_counts().to_dict(),
             "tcbp_jobs_share_of_moved": float((moved.gpu_decoder == "tcbp_jobs_sc_gpu").mean()),
             "tesseract_share_of_moved_cpu_choices": float((moved.cpu_decoder == "tesseract").mean()),
             "speedup_median": float(np.median(ratio)),
             "speedup_p10_p90": [float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))],
             "speedup_p25_p75": [float(np.quantile(ratio, 0.25)), float(np.quantile(ratio, 0.75))],
             "speedup_below_1": int((ratio < 1).sum()),
             "speedup_min_max": [float(ratio.min()), float(ratio.max())]}
        r = ref[objective]
        s["matches_gpu_decisions_json"] = bool(
            s["circuits"] == r["circuits"] and s["moved_to_gpu"] == r["recommends_a_gpu_decoder"]
            and s["same_algorithm_on_the_gpu"] == r["same_algorithm_on_the_gpu"] and s["gpu_choices"] == r["gpu_choices"]
            and s["cpu_choices_kept"] == r["cpu_choices_kept"]
            and np.isclose(s["speedup_median"], r["speedup_where_gpu_chosen_median"], rtol=1e-9)
            and np.allclose(s["speedup_p10_p90"], r["speedup_where_gpu_chosen_p10_p90"], rtol=1e-9))
        s["ratio"] = ratio
        out[objective] = s
    return out


# ---------------------------------------------------------------------------------------------------------------
# drawing

def inch(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def kilo(v, _=None):
    return f"{v / 1000:g}k"


LABEL = {  # offsets (points) and alignment of the baselines' direct labels in (a)
    "everything": (0, -5, "center", "top"), "always tesseract": (0, -5, "center", "top"),
    "always bposd": (-5, 0, "right", "center"), "always relay_bp": (5, 0, "left", "center"),
    "always bplsd": (5, 2, "left", "center"), "always belief_find": (5, -2.5, "left", "center"),
    "oracle": (-6, 0, "right", "center"),
}
SPLIT = 80   # (a): policies above this good-enough share go to the upper axes


def draw_campaign(hi, lo, e, cue_y):
    pol = e["policies"]
    for key, label, color, marker in POLICIES:
        p = pol[key]
        y = 100 * p["good_enough_below"]
        mm = key.startswith("matchmaker")
        (hi if y > SPLIT else lo).scatter(p["cpu_hours"], y, marker=marker, color=color,
                                          s=(40 if key == "oracle" else 18 if mm else 15),
                                          edgecolor=ORACLE if key == "oracle" else "black",
                                          lw=0.4, zorder=4 if mm else 3, clip_on=False)
    for ax in (hi, lo):
        ax.set_xscale("log")
        ax.set_xlim(900, 30000)
        ax.set_xticks([1000, 2000, 5000, 10000, 20000])
        ax.xaxis.set_major_formatter(kilo)
        ax.minorticks_off()
    hi.set_ylim(86, 101.5)
    hi.set_yticks([90, 95, 100])
    lo.set_ylim(10, 77)
    lo.set_yticks([20, 40, 60])
    hi.spines["bottom"].set_visible(False)
    hi.tick_params(axis="x", length=0, labelbottom=False)
    # break marks on the y axis
    mark = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, ls="none", color="#c3c2b7", mec="#c3c2b7", mew=0.7,
                clip_on=False)
    hi.plot([0], [0], transform=hi.transAxes, **mark)
    lo.plot([0], [1], transform=lo.transAxes, **mark)
    for key, (dx, dy, ha, va) in LABEL.items():
        p = pol[key]
        y = 100 * p["good_enough_below"]
        (hi if y > SPLIT else lo).annotate(p["label"].replace("Always ", ""), (p["cpu_hours"], y), xytext=(dx, dy),
                                           textcoords="offset points", ha=ha, va=va, fontsize=5.5,
                                           color=INK if key == "oracle" else INK2)
    lo.set_xlabel("CPU-hours of the campaign")
    # what Matchmaker leaves undecoded above threshold
    mm = pol["matchmaker, accurate"]
    pilot = sorted(100 * pol[k]["above_threshold_not_decoded"]
                   for k in ("matchmaker + pilot, accurate", "matchmaker + pilot, cheapest"))
    hi.text(0.42, 0.65, f"Above threshold, not decoded:\n{100 * mm['above_threshold_not_decoded']:.1f}% "
            f"(+ pilot: {pilot[0]:.1f}–{pilot[1]:.1f}%)", transform=hi.transAxes, ha="left", va="top",
            fontsize=5.5, color=MATCHMAKER, linespacing=1.15)
    handles = [Line2D([], [], ls="", marker=mk, markersize=3.6, markerfacecolor=c, markeredgecolor="black",
                      markeredgewidth=0.4, label=label) for key, label, c, mk in POLICIES if key.startswith("matchmaker")]
    lo.legend(handles=handles, ncol=1, loc="center right", bbox_to_anchor=(1.0, 0.5), handletextpad=0.1,
              handlelength=0.9, borderaxespad=0.1, labelspacing=0.2, fontsize=5.5)
    hi.text(0.5, cue_y, "Higher is better ↑   Lower is better ←", transform=hi.transAxes, ha="center", va="bottom",
            fontweight="bold", color=BETTER, fontsize=6)


def cdf(ax, values, **kw):
    v = np.sort(values)
    y = 100 * np.arange(1, len(v) + 1) / len(v)
    ax.step(np.r_[v[0], v], np.r_[0, y], where="post", **kw)


def draw_live(ax, lv):
    p10, p25, p50, p75, p90 = lv["ratio_quantiles_p10_p25_p50_p75_p90"]
    ax.axvspan(p25, p75, color=MATCHMAKER, alpha=0.10, lw=0, zorder=1)
    ax.axvline(1, color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    cdf(ax, lv["ratio"], color=MATCHMAKER, lw=1.1, zorder=3)
    ax.plot([p50], [50], "o", color=MATCHMAKER, markeredgecolor="black", markeredgewidth=0.4, markersize=3.6, zorder=4)
    ax.annotate(f"median {p50:.2f}×", (p50, 50), xytext=(-5, 3), textcoords="offset points", ha="right",
                va="bottom", fontsize=5.5, color=INK)
    ax.text((p25 * p75) ** 0.5, 101, f"IQR {p25:.2f}–{p75:.2f}×", ha="center", va="bottom", fontsize=5.5,
            color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 10)
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1×", "0.3×", "1×", "3×", "10×"])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Decode time per circuit, live ÷ simulated")
    ax.set_ylabel("Circuits decoded in both (%)")
    ax.text(0.97, 0.05, f"All {lv['circuits']} circuits:\n{lv['cpu_hours_live']:.0f} CPU-h live,\n"
            f"{lv['cpu_hours_simulated']:.0f} CPU-h simulated;\nsame outcome on {lv['same_outcome']}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color=INK2, linespacing=1.2)


def draw_gpu(ax, g):
    style = {"accurate": dict(color=MATCHMAKER, lw=1.1, ls="-"),
             "cheapest": dict(color=MATCHMAKER_LIGHT, lw=1.1, ls=(0, (3, 1)))}
    handles = []
    for objective in ("accurate", "cheapest"):
        s = g[objective]
        cdf(ax, s["ratio"], zorder=3, **style[objective])
        m = s["speedup_median"]
        handles.append(Line2D([], [], **style[objective], label=f"{objective.capitalize()}: {100 * s['moved_share']:.0f}% moved,\n"
                                    f"median {m:,.0f}×"))
    ax.axvline(1, color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1e6)
    ax.set_xticks([1, 1e2, 1e4, 1e6], ["1×", r"$10^2$×", r"$10^4$×", r"$10^6$×"])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Predicted time per shot, CPU ÷ GPU choice")
    ax.set_ylabel("Circuits moved to a GPU decoder (%)")
    ax.legend(handles=handles, loc="upper left", handlelength=1.6, handletextpad=0.3, borderaxespad=0.2,
              fontsize=5.5, labelspacing=0.4, frameon=True, facecolor="white", edgecolor="none", framealpha=1,
              borderpad=0.2)
    tc = [100 * g[o]["tcbp_jobs_share_of_moved"] for o in ("accurate", "cheapest")]
    ax.text(0.97, 0.05, f"GPU choice: TCBP-JOBS for\n{tc[0]:.1f}% (acc.) / {tc[1]:.1f}% (ch.)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5, color=INK2, linespacing=1.2)
    better(ax, "right")


def draw(e, lv, g):
    apply()
    fig = plt.figure(figsize=(TEXT, 2.0))
    y0, h = 0.38, 1.32                                   # axes bottom and height, inches
    gap, h_lo = 0.07, 0.52
    lo = inch(fig, 0.34, y0, 1.92, h_lo)
    hi = inch(fig, 0.34, y0 + h_lo + gap, 1.92, h - h_lo - gap)
    ax_b = inch(fig, 2.74, y0, 1.80, h)
    ax_c = inch(fig, 5.04, y0, 1.80, h)
    W, H = fig.get_size_inches()
    fig.text(0.06 / W, (y0 + h / 2) / H, "Good enough, below threshold (%)", rotation=90, ha="center", va="center",
             fontsize=6.5, color=INK2)
    h_hi = h - h_lo - gap
    draw_campaign(hi, lo, e, 1 + 0.03 * h / h_hi)
    draw_live(ax_b, lv)
    draw_gpu(ax_c, g)
    panel_title(hi, "a", "Campaign cost and accuracy", y=1 + 0.13 * h / h_hi)
    panel_title(ax_b, "b", "Live run vs. simulated replay")
    panel_title(ax_c, "c", "With a GPU (predicted)")
    save(fig, NAME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute-gpu", action="store_true", help="recompute the per-circuit GPU decisions")
    ap.add_argument("--rev", default="HEAD", help="git revision of the package and model ('' = working tree)")
    a = ap.parse_args()
    per_circuit = recompute_gpu(a.rev) if a.recompute_gpu or not GPU_CACHE.exists() else pd.read_csv(GPU_CACHE)
    e, lv, g = end_to_end(), live(), gpu(per_circuit)
    for objective, s in g.items():
        print(f"GPU {objective}: {s['moved_to_gpu']}/{s['circuits']} moved ({100 * s['moved_share']:.1f}%), median "
              f"{s['speedup_median']:.1f}x, p10-p90 {s['speedup_p10_p90'][0]:.1f}-{s['speedup_p10_p90'][1]:.0f}x, "
              f"matches gpu_decisions.json: {s['matches_gpu_decisions_json']}")
    q = lv["ratio_quantiles_p10_p25_p50_p75_p90"]
    print(f"live: {lv['decoded_in_both']} decoded in both, median {q[2]:.2f}, IQR {q[1]:.2f}-{q[3]:.2f}, "
          f"10-90% {q[0]:.2f}-{q[4]:.2f}; {lv['cpu_hours_live']:.1f} vs {lv['cpu_hours_simulated']:.1f} CPU-h")
    draw(e, lv, g)
    strip = lambda d: {k: v for k, v in d.items() if k != "ratio"}   # noqa: E731
    (HERE / f"{NAME}.json").write_text(json.dumps({
        "a_end_to_end": e,
        "b_live": strip(lv),
        "c_gpu": {"tie": TIE, "rev": a.rev, "per_circuit_file": GPU_CACHE.name,
                  **{k: strip(v) for k, v in g.items()}},
    }, indent=1))


if __name__ == "__main__":
    main()
