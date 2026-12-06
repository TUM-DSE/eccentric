"""The "cheapest" objective's tolerance and confidence against the "accurate" objective's tie, on held-out codes
(10 folds over codes, calibrated, as reports/REPORT.md): good-enough share and median time relative to the cheapest
good-enough decoder, on every circuit with two measured decoders and on the complete set (all five of BP-OSD,
BP-LSD, BeliefFind, Relay-BP, Tesseract measured), scored as qec_matchmaker.evaluate (a choice not measured on the
circuit falls back to BP-OSD).

python experiments/objective_sweep.py [jobs] -> experiments/results/objective_sweep.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qec_matchmaker.dataset import load_dataset  # noqa: E402
from qec_matchmaker.evaluate import COMPLETE, cross_val_predictions  # noqa: E402
from qec_matchmaker.recommend import recommend  # noqa: E402

POLICIES = ([("accurate", dict(tie=t)) for t in (1.0, 1.1, 1.25, 1.5)] +
            [("cheapest", dict(tolerance=tol, confidence=c)) for tol in (1.25, 1.5, 2.0, 3.0, 5.0) for c in (0.5, 0.8)])

df, _ = load_dataset(os.path.join(ROOT, "data"))
pred = cross_val_predictions(df, folds=10, calibrate=True, n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 5)
m = df[(df.status == "measured") & (df.ms_per_shot > 0)]
m = m[m.groupby("circuit_key").decoder.transform("size") >= 2]
m = m[m.circuit_key.isin(set(pred.circuit_key))]
predicted = dict(tuple(pred.groupby("circuit_key", sort=False)))
rows = []
for key, s in m.groupby("circuit_key", sort=False):
    ler, ms = dict(zip(s.decoder, s.ler)), dict(zip(s.decoder, s.ms_per_shot))
    best = s.loc[s.ler.idxmin()]
    good = set(s[~(s.ler_low > best.ler_high)].decoder)
    cheapest_ms = s[s.decoder.isin(good)].ms_per_shot.min()
    complete = COMPLETE <= set(ler)
    for objective, kw in POLICIES:
        d = recommend(predicted[key], objective, **kw).decoder
        used = d if d in ler else ("bposd" if "bposd" in ler else min(ler, key=ler.get))
        rows.append({"circuit_key": key, "family": s.family.iloc[0] if "family" in s else "", "complete": complete,
                     "policy": f"{objective} " + " ".join(f"{k}={v}" for k, v in kw.items()), "chosen": d,
                     "good": used in good, "time": ms[used] / cheapest_ms})
r = pd.DataFrame(rows)
summary = []
for subset, part in (("all", r), ("complete", r[r.complete])):
    for policy, g in part.groupby("policy", sort=False):
        summary.append({"subset": subset, "policy": policy, "circuits": len(g), "good_enough": g.good.mean(),
                        "median_time": g.time.median(), "mean_log10_time": np.log10(g.time).mean(),
                        "tesseract": int((g.chosen == "tesseract").sum())})
out = pd.DataFrame(summary)
out.to_csv(os.path.join(ROOT, "experiments", "results", "objective_sweep.csv"), index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
