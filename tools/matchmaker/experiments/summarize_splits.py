"""Summary tables of the held-out splits (reports/metrics.json and experiments/{generalization,extrapolation,
operations}/metrics_*.json), for the "Current results" sections of GENERALIZATION.md, EXTRAPOLATION.md and
OPERATIONS.md.

python experiments/summarize_splits.py generalization|extrapolation|operations
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def row(m):
    t = m["time"]["decoders"]
    rec = m["recommendation"]["policies"]
    comp = m["recommendation"].get("complete", {}).get("policies", {})
    within = lambda d: t.get(d, {}).get("within_3x")
    return {"folds": m["setup"]["folds"], "circuits": m["setup"]["circuits"], "regime": m["regime"]["accuracy"],
            "ler": f'{m["ler"]["median_abs_log10_error"]:.2f} / {m["ler"]["p90_abs_log10_error"]:.2f}',
            "cov": m["ler"]["coverage_q10_q90"], "time": within("all"), "relay": within("relay_bp"),
            "tess": within("tesseract"),
            "choice": f'{pct(rec["recommend, accurate"]["good_enough"])} / {pct(rec["recommend, cheapest"]["good_enough"])}',
            "complete": comp.get("recommend, accurate", {}).get("good_enough")}


def worst(m, n=5, min_circuits=10):
    g = [(k, v) for k, v in m["per_group"].items() if v["circuits"] >= min_circuits and v.get("ler_median_error") is not None]
    g.sort(key=lambda kv: -kv[1]["ler_median_error"])
    return ", ".join(f'{k} {v["ler_median_error"]:.2f} ({v["circuits"]})' for k, v in g[:n])


HEAD = ("| held out | folds | regime correct | best LER median / p90 error (decades) | in [q10, q90] | time within 3x "
        "| Relay-BP / Tesseract time within 3x | choice good enough (accurate / cheapest) | all five measured: accurate good enough |\n"
        "|---|---|---|---|---|---|---|---|---|")


def line(name, r):
    return (f'| {name} | {r["folds"]} | {pct(r["regime"])} | {r["ler"]} | {pct(r["cov"])} | {pct(r["time"])} | '
            f'{pct(r["relay"])} / {pct(r["tess"])} | {r["choice"]} | {pct(r["complete"])} |')


def main(what):
    base = load("reports/metrics.json")
    out = []
    if what == "generalization":
        out += [HEAD, line("code (baseline)", row(base))]
        for g, name in (("family", "code family"), ("backend", "device"), ("error_type", "noise model")):
            m = load(f"experiments/generalization/metrics_{g}.json")
            out.append(line(name, row(m)))
        out += [""] + [f'- worst {"families" if name == "family" else name + "s"} (median best-LER error, decades; circuits): '
                       f'{worst(load(f"experiments/generalization/metrics_{g}.json"))}'
                       for g, name in (("family", "family"), ("backend", "device"), ("error_type", "noise model"))]
    elif what == "extrapolation":
        out += [HEAD.replace("held out |", "split | model |").replace("|---|", "|---|---|", 1),
                line("held-out codes | laws", row(base))]
        for g, name in (("largest", "largest 20%"), ("quietest", "quietest 20%"), ("next_distance", "next distance")):
            for suffix, model in (("_no_laws", "trees"), ("", "**laws**")):
                out.append(line(f"{name} | {model}", row(load(f"experiments/extrapolation/metrics_{g}{suffix}.json"))))
    elif what == "operations":
        out += [HEAD, line("code (baseline)", row(base)),
                line("all operations, from memory only", row(load("experiments/operations/metrics_operations.json")))]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
