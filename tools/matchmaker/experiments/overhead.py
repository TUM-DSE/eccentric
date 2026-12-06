"""What a prediction costs: per circuit, the time to read it and extract its features (detector error model,
decomposition check) and the time to predict and recommend with the packaged model, against the CPU time the
sweep spent decoding it with every decoder. One core (OMP_NUM_THREADS=1), circuits sampled across sizes.

python experiments/overhead.py <eccentric-validation dir> [--per-bin 8] [--seed 0]
Writes experiments/results/overhead.csv and experiments/OVERHEAD.md.
"""
import argparse
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"  # one core, whatever the caller set
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stim  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qec_matchmaker.dataset import load_dataset  # noqa: E402
from qec_matchmaker.features import features_from_circuit  # noqa: E402
from qec_matchmaker.models import ModelBundle  # noqa: E402
from qec_matchmaker.recommend import recommend  # noqa: E402


def circuit_path(base, key):
    run, name = key.split("/", 1)
    return os.path.join(base, run, "circuits", name + ".stim")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("--per-bin", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    df, _ = load_dataset(os.path.join(ROOT, "data"))
    cost = df.assign(cpu_s=df.shots * df.ms_per_shot / 1000).groupby("circuit_key").agg(
        detectors=("detectors", "first"), decode_cpu_s=("cpu_s", "sum"))
    cost = cost[[os.path.exists(circuit_path(a.base, k)) for k in cost.index]]
    bins = pd.cut(np.log10(cost.detectors), np.arange(0.5, 4.5, 0.25))
    sample = cost.groupby(bins, observed=True).apply(
        lambda g: g.sample(min(len(g), a.per_bin), random_state=a.seed)).reset_index(level=0, drop=True)
    bundle = ModelBundle.load(os.path.join(ROOT, "qec_matchmaker", "model"))
    bundle.predict({**features_from_circuit(stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")), "code_distance": 3})  # warm up
    rows = []
    for key, r in sample.iterrows():
        t0 = time.perf_counter()
        circuit = stim.Circuit.from_file(circuit_path(a.base, key))
        feats = features_from_circuit(circuit)
        t1 = time.perf_counter()
        choice = recommend(bundle.predict(feats), "cheapest")
        t2 = time.perf_counter()
        rows.append({"circuit_key": key, "detectors": int(r.detectors), "features_s": t1 - t0, "predict_s": t2 - t1,
                     "total_s": t2 - t0, "decode_cpu_s": r.decode_cpu_s, "decoder": choice.decoder})
        print(f"{r.detectors:6.0f} det  features {t1 - t0:7.3f} s  predict {t2 - t1:6.3f} s", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "experiments", "results", "overhead.csv"), index=False)
    q = lambda s, x: float(np.quantile(s, x))
    lines = ["# What a prediction costs", "",
             f"{len(out)} circuits sampled across sizes ({out.detectors.min()} to {out.detectors.max()} detectors), one "
             "core of the training machine, packaged model (`experiments/overhead.py`; per circuit: "
             "`results/overhead.csv`). Features: reading the circuit, its detector error model and the decomposition "
             "check; predict: all models and the recommendation. Decode: the CPU time ECCentric's sweep spent on the "
             "circuit with every decoder it ran.", "",
             "| | median | p90 | max |", "|---|---|---|---|"]
    for col, name in (("features_s", "features (s)"), ("predict_s", "predict + recommend (s)"),
                      ("total_s", "total (s)"), ("decode_cpu_s", "decode, all decoders (CPU-s)")):
        lines.append(f"| {name} | {q(out[col], .5):.3g} | {q(out[col], .9):.3g} | {out[col].max():.3g} |")
    ratio = out.total_s / out.decode_cpu_s
    lines += ["", f"Prediction / decoding cost: median {q(ratio, .5):.2g}, p90 {q(ratio, .9):.2g}, max {ratio.max():.2g}.", "",
              "By size (detectors): median total seconds", "", "| detectors | circuits | features (s) | predict (s) |",
              "|---|---|---|---|"]
    for lo, hi in ((0, 100), (100, 1000), (1000, 10 ** 6)):
        s = out[(out.detectors >= lo) & (out.detectors < hi)]
        if len(s):
            lines.append(f"| {lo}-{hi if hi < 10 ** 6 else ''} | {len(s)} | {s.features_s.median():.3g} | {s.predict_s.median():.3g} |")
    with open(os.path.join(ROOT, "experiments", "OVERHEAD.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
