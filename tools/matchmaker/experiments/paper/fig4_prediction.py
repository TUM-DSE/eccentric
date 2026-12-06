"""Figure 4 (RQ1): how accurately Matchmaker predicts the best LER and the decode time of circuits of unseen codes.

Held-out predictions: 10-fold GroupKFold over codes (every circuit is predicted by models trained without its
code), [q10, q90] intervals conformalized within each fold. They are cached by scripts/make_figures.py:predictions()
in experiments/cache/cv_code_<digest of data/dataset.csv>.pkl; this script reads that cache and never recomputes
it. Scored exactly as qec_matchmaker.evaluate._ler and _time, and checked against reports/metrics.json:
- (a) per circuit whose best decode is measured: predicted median best LER vs the measured best LER (floored at
  LER_FLOOR); median |log10 error|, share inside [q10, q90], share within 3x;
- (b) per decode with a time (ms per shot > 0) and a prediction: predicted median vs measured ms per shot;
- (c) per decoder with at least MIN_DECODES such decodes: share within 3x and share inside [q10, q90].
The figure does not depend on the recommendation objective (no recommend() call), so the tie rule of the 6 Dec
2026 retrain (recommend.TIE = 1.1) leaves it unchanged; a new dataset changes the cache digest and every number.

    python experiments/paper/fig4_prediction.py   # writes fig4_prediction.{pdf,png,json}; PDF also to the paper

Needs pandas >= 3: the cache is a pandas-3 pickle, and the digest of the table differs under pandas 2 (string
dtypes hash differently). dataset.csv holds CPU decoders only, so circuit_labels() gives the same best LER with
or without the retrain's "CPU decoders only" reference in models.py.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter

from _style import (TEXT, ROOT, OUT, INK, INK2, MATCHMAKER, MATCHMAKER_LIGHT, DECODER_NAME, DECODER_ORDER, apply, better,
                    panel_title, save)

sys.path.insert(0, str(ROOT))
from qec_matchmaker.dataset import load_dataset  # noqa: E402
from qec_matchmaker.models import LER_FLOOR, circuit_labels  # noqa: E402

MIN_DECODES = 50          # decoders with fewer timed held-out decodes get no bar in (c)
WITHIN = np.log10(3)      # "within 3x", in decades
TARGET = 0.80             # nominal coverage of [q10, q90]
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def held_out():
    df, _ = load_dataset(str(ROOT / "data"))
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]
    path = ROOT / "experiments" / "cache" / f"cv_code_{digest}.pkl"
    if not path.exists():
        raise SystemExit(f"no held-out predictions for this table ({path.name}): run scripts/make_figures.py first")
    try:
        return df, pd.read_pickle(path), path.name
    except TypeError as e:  # pickled by pandas 3 (string dtypes); pandas 2 cannot read it
        raise SystemExit(f"{path.name} needs pandas >= 3 to load (this is pandas {pd.__version__}): {e}")


def ler_points(df, pred):
    """Per circuit whose best decode is measured: log10 measured best LER and log10 predicted q10, q50, q90"""
    labels = circuit_labels(df)
    labels = labels[labels.best_status == "measured"]
    first = pred.groupby("circuit_key").first().reindex(labels.index)
    y = np.log10(np.clip(labels.best_ler.to_numpy(float), LER_FLOOR, 1))
    q = np.log10(first[["ler_q10", "ler_q50", "ler_q90"]].to_numpy(float))
    return y, q


def time_points(df, pred):
    """Per decode with a time and a prediction: decoder, log10 measured ms per shot, log10 predicted q10, q50, q90;
    and the timed decodes without a prediction, per decoder (a decoder that ran on one code only, Chromobius, is
    never in the training data of the fold that holds that code out)"""
    t = df[df.ms_per_shot > 0][["circuit_key", "decoder", "ms_per_shot"]].merge(
        pred[["circuit_key", "decoder", "ms_q10", "ms_q50", "ms_q90"]], on=["circuit_key", "decoder"])
    unpredicted = {str(d): int(n) for d, n in t[t.ms_q50.isna()].decoder.value_counts().items()}
    t = t.dropna(subset=["ms_q50"])
    return (t.decoder.to_numpy(), np.log10(t.ms_per_shot.to_numpy()),
            np.log10(t[["ms_q10", "ms_q50", "ms_q90"]].to_numpy(float)), unpredicted)


def scores(y, q):
    err = np.abs(q[:, 1] - y)
    return {"n": int(len(y)), "median_abs_log10_error": float(np.median(err)),
            "p90_abs_log10_error": float(np.quantile(err, 0.9)), "within_3x": float(np.mean(err <= WITHIN)),
            "coverage_q10_q90": float(np.mean((q[:, 0] <= y) & (y <= q[:, 2])))}


def regime(df, pred):
    labels = circuit_labels(df)
    guess = (pred.groupby("circuit_key").p_above.first().reindex(labels.index) > 0.5).to_numpy()
    return {"circuits": int(len(labels)), "above_threshold": float(labels.above.mean()),
            "accuracy": float((guess == labels.above.to_numpy()).mean())}


def check(numbers):
    """Every aggregate against the committed reports/metrics.json; returns the mismatches"""
    m = json.loads((ROOT / "reports/metrics.json").read_text())
    pairs = [("regime accuracy", numbers["regime"]["accuracy"], m["regime"]["accuracy"]),
             ("regime circuits", numbers["regime"]["circuits"], m["regime"]["circuits"]),
             ("ler circuits", numbers["ler"]["n"], m["ler"]["circuits"]),
             ("ler median error", numbers["ler"]["median_abs_log10_error"], m["ler"]["median_abs_log10_error"]),
             ("ler p90 error", numbers["ler"]["p90_abs_log10_error"], m["ler"]["p90_abs_log10_error"]),
             ("ler coverage", numbers["ler"]["coverage_q10_q90"], m["ler"]["coverage_q10_q90"]),
             ("time unpredicted", numbers["time_unpredicted"], m["time"]["unpredicted"])]
    for d, s in [("all", numbers["time"]), *numbers["time_per_decoder"].items()]:
        ref = m["time"]["decoders"].get(d)
        if ref is None:
            pairs.append((f"time {d} (missing in metrics.json)", s["n"], None))
            continue
        pairs += [(f"time {d} decodes", s["n"], ref["decodes"]), (f"time {d} within 3x", s["within_3x"], ref["within_3x"]),
                  (f"time {d} coverage", s["coverage_q10_q90"], ref["coverage_q10_q90"]),
                  (f"time {d} median error", s["median_abs_log10_error"], ref["median_abs_log10_error"])]
    return [(k, a, b) for k, a, b in pairs if b is None or abs(a - b) > 1e-9]


def powers(ax, unit=""):
    """Log10 axes labelled as powers of ten"""
    def f(v, _):
        e = int(round(v))
        return "1" + unit if e == 0 else f"$10^{{{e}}}${unit}"
    ax.xaxis.set_major_formatter(FuncFormatter(f))
    ax.yaxis.set_major_formatter(FuncFormatter(f))


def parity(ax, x, y, lo, hi, ticks, gridsize, what):
    """Hexbin density of predicted (y) vs measured (x), the diagonal and a shaded 3x band"""
    span = np.array([lo, hi])
    ax.fill_between(span, span - WITHIN, span + WITHIN, color="#e9e8e3", lw=0, zorder=0)
    hb = ax.hexbin(x, y, gridsize=gridsize, extent=(lo, hi, lo, hi), norm=LogNorm(vmin=1), mincnt=1,
                   cmap=LinearSegmentedColormap.from_list("mm", RAMP), linewidths=0.15, edgecolors="white", zorder=2)
    ax.plot(span, span, color=INK2, lw=0.6, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.tick_params(length=2, pad=1.5, labelsize=6)
    # density scale, inside the empty lower-right corner
    cax = ax.inset_axes([0.55, 0.075, 0.39, 0.045])
    cb = ax.figure.colorbar(hb, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1, width=0.4)
    cticks = [t for t in (1, 10, 100, 1000) if t <= hb.get_array().max()]
    cb.set_ticks(cticks)
    cb.set_ticklabels([{1: "1", 10: "10"}.get(t, f"$10^{{{int(np.log10(t))}}}$") for t in cticks])
    cax.set_title(what, fontsize=5.5, color=INK2, pad=1.5)
    return hb


def note(ax, lines):
    ax.text(0.035, 0.985, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=6, color=INK,
            linespacing=1.2, zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))


def draw(y_ler, q_ler, dec, y_t, q_t, numbers):
    apply()
    # powers of ten in the text font (mathtext defaults to DejaVu)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "sans",
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(TEXT, 2.0))
    # (a) and (b) square, (c) takes the rest; positions in figure fractions
    W, H = TEXT, 2.0
    bottom, height = 0.37 / H, 1.32 / H
    side = height * H / W
    ax_a = fig.add_axes([0.40 / W, bottom, side, height])
    ax_b = fig.add_axes([2.10 / W, bottom, side, height])
    ax_c = fig.add_axes([3.80 / W, bottom, 1 - 3.80 / W - 0.04 / W, height])

    lo, hi = -6.0, 0.4
    parity(ax_a, y_ler, q_ler[:, 1], lo, hi, [-6, -4, -2, 0], 30, "circuits")
    powers(ax_a)
    ax_a.set_xlabel("Measured best LER", labelpad=1.5)
    ax_a.set_ylabel("Predicted best LER (median)", labelpad=1.5)
    s = numbers["ler"]
    note(ax_a, [f"{s['n']:,} circuits", "median error", f"{s['median_abs_log10_error']:.2f} decades",
                f"{100 * s['coverage_q10_q90']:.0f}% in [q10, q90]"])
    panel_title(ax_a, "a", "Best logical error rate")

    lo, hi = -5.0, 6.0
    parity(ax_b, y_t, q_t[:, 1], lo, hi, [-3, 0, 3, 6], 30, "decodes")
    powers(ax_b)
    ax_b.set_xlabel("Measured time per shot (ms)", labelpad=1.5)
    ax_b.set_ylabel("Predicted time per shot (ms)", labelpad=1.5)
    s = numbers["time"]
    note(ax_b, [f"{s['n']:,} decodes", f"{100 * s['within_3x']:.0f}% within 3×",
                f"{100 * s['coverage_q10_q90']:.0f}% in [q10, q90]"])
    panel_title(ax_b, "b", "Decode time per shot")

    # (c) per decoder, "All" first
    per = numbers["time_per_decoder"]
    groups = ["all"] + list(per)
    stats = [numbers["time"]] + [per[d] for d in per]
    x = np.arange(len(groups), dtype=float)
    x[1:] += 0.5                                   # a gap after "All"
    w = 0.38
    within = [100 * s["within_3x"] for s in stats]
    cover = [100 * s["coverage_q10_q90"] for s in stats]
    ax_c.bar(x - w / 2, within, w, color=MATCHMAKER, edgecolor="black", lw=0.4, zorder=2)
    ax_c.bar(x + w / 2, cover, w, color=MATCHMAKER_LIGHT, edgecolor="black", lw=0.4, hatch="////", zorder=2)
    ax_c.axhline(100 * TARGET, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["All"] + [DECODER_NAME[d] for d in per], rotation=30, ha="right", rotation_mode="anchor")
    ax_c.tick_params(axis="x", length=0, pad=2)
    ax_c.tick_params(axis="y", length=2, pad=1.5)
    ax_c.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax_c.set_ylim(0, 129)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Held-out decodes (%)", labelpad=1.5)
    ax_c.grid(axis="x", visible=False)
    handles = [Patch(facecolor=MATCHMAKER, edgecolor="black", lw=0.4, label="Within 3×"),
               Patch(facecolor=MATCHMAKER_LIGHT, edgecolor="black", lw=0.4, hatch="////", label="In [q10, q90]"),
               Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="80% target of [q10, q90]")]
    ax_c.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.005), handlelength=1.6,
                handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)
    better(ax_c, "higher")
    panel_title(ax_c, "c", "Time accuracy per decoder")
    return fig


def main():
    df, pred, cache = held_out()
    y_ler, q_ler = ler_points(df, pred)
    dec, y_t, q_t, unpredicted = time_points(df, pred)
    per = {}
    for d in DECODER_ORDER:
        mask = dec == d
        if mask.sum() >= MIN_DECODES:
            per[d] = scores(y_t[mask], q_t[mask])
    skipped = {d: int((dec == d).sum()) for d in sorted(set(dec)) if d not in per}
    numbers = {"cache": cache, "split": "10-fold GroupKFold over codes, conformalized [q10, q90]",
               "regime": regime(df, pred), "ler": scores(y_ler, q_ler), "time": scores(y_t, q_t),
               "time_unpredicted": sum(unpredicted.values()), "time_unpredicted_by_decoder": unpredicted,
               "time_per_decoder": per, "decoders_below_min_decodes": skipped, "min_decodes": MIN_DECODES}
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    numbers["shown"] = {
        "a": {"circuits": numbers["ler"]["n"], "median_error_decades": f"{numbers['ler']['median_abs_log10_error']:.2f}",
              "in_q10_q90": pct(numbers["ler"]["coverage_q10_q90"])},
        "b": {"decodes": numbers["time"]["n"], "within_3x": pct(numbers["time"]["within_3x"]),
              "in_q10_q90": pct(numbers["time"]["coverage_q10_q90"])},
        "c": {DECODER_NAME.get(d, "All"): {"within_3x": pct(s["within_3x"]), "in_q10_q90": pct(s["coverage_q10_q90"]),
                                           "decodes": s["n"]}
              for d, s in [("all", numbers["time"]), *per.items()]} | {"target": pct(TARGET)}}
    mismatches = check(numbers)
    numbers["metrics_json_mismatches"] = [{"metric": k, "here": a, "metrics.json": b} for k, a, b in mismatches]
    for k, a, b in mismatches:
        print(f"MISMATCH {k}: {a} here, {b} in reports/metrics.json")
    print(f"LER: {numbers['ler']['n']} circuits, median error {numbers['ler']['median_abs_log10_error']:.3f} decades, "
          f"coverage {numbers['ler']['coverage_q10_q90']:.3f}, within 3x {numbers['ler']['within_3x']:.3f}")
    print(f"time: {numbers['time']['n']} decodes, within 3x {numbers['time']['within_3x']:.3f}, "
          f"coverage {numbers['time']['coverage_q10_q90']:.3f}")
    for d, s in per.items():
        print(f"  {DECODER_NAME[d]:12s} {s['n']:5d}  within 3x {100 * s['within_3x']:5.1f}%  "
              f"coverage {100 * s['coverage_q10_q90']:5.1f}%")
    fig = draw(y_ler, q_ler, dec, y_t, q_t, numbers)
    save(fig, "fig4_prediction")
    (OUT / "fig4_prediction.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
