import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from qec_matchmaker.dataset import LABELS
from qec_matchmaker.models import ModelBundle, circuit_features, circuit_labels, regret_rows, train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Synthetic truth: log10 best LER = 2 log10(det_fire_mean) + 1.5; each decoder a fixed LER factor over the
# best; log10 ms per shot = a + b log10(mechanisms)
REGRET = {"tesseract": 1.0, "bposd": 1.3, "mwpm": 2.0}
TIME = {"tesseract": (-4.0, 1.5), "bposd": (-2.0, 1.0), "mwpm": (-3.0, 0.8)}


def true_ler(fire):
    return np.minimum(0.95, 10 ** (2 * np.log10(fire) + 1.5))


def true_ms(decoder, mechanisms):
    a, b = TIME[decoder]
    return 10 ** (a + b * np.log10(mechanisms))


def wilson(errors, shots, z=1.96):
    p = errors / shots
    denom = 1 + z * z / shots
    centre = (p + z * z / (2 * shots)) / denom
    half = z * np.sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots)) / denom
    return centre - half, centre + half


def synthetic_features(circuits, seed):
    rng = np.random.default_rng(seed)
    fire, mechanisms = 10 ** rng.uniform(-3, -0.5, circuits), 10 ** rng.uniform(2, 5, circuits)
    return pd.DataFrame({"circuit_key": [f"s{seed}/c{i}" for i in range(circuits)], "detectors": mechanisms / 10,
                         "mechanisms": mechanisms, "det_fire_mean": fire, "error_mass": fire * mechanisms / 10,
                         "decomposable": (np.arange(circuits) % 2).astype(float), "graphlike": math.nan})


def synthetic_table(circuits=240, codes=12, seed=0, timeout_ms=None):
    """A training table with known relationships; tesseract decodes slower than timeout_ms time out"""
    rng = np.random.default_rng(seed + 1000)
    rows = []
    for i, f in synthetic_features(circuits, seed).iterrows():
        best = true_ler(f.det_fire_mean) * 10 ** rng.normal(0, 0.05)
        for decoder in REGRET:
            if decoder == "mwpm" and not f.decomposable:
                continue
            ler = min(1.0, best * REGRET[decoder])
            ms = true_ms(decoder, f.mechanisms) * 10 ** rng.normal(0, 0.05)
            row = {**f.to_dict(), "code": f"code{i % codes}", "decoder": decoder}
            if timeout_ms and decoder == "tesseract" and ms > timeout_ms:
                rows.append({**row, "status": "timeout", "timeout_s": timeout_ms * 100 / 1000})
                continue
            shots = int(400 / ler) + 100
            errors = rng.binomial(shots, ler)
            low, high = wilson(errors, shots)
            rows.append({**row, "status": "measured" if errors >= 100 else "low statistics", "shots": shots,
                         "errors": errors, "ler": errors / shots, "ler_low": low, "ler_high": high, "ms_per_shot": ms})
    table = pd.DataFrame(rows)
    return table.reindex(columns=list(table.columns) + [c for c in LABELS if c not in table.columns])


@pytest.fixture(scope="module")
def bundle():
    return train(synthetic_table())


@pytest.fixture(scope="module")
def fresh(bundle):
    features = synthetic_features(120, seed=7)
    return features, bundle.predict(features)


def test_labels_follow_the_definitions():
    rows = [("a", "bposd", "measured", 200, 0.02, 0.018, 0.022), ("a", "tesseract", "upper bound", 0, 0.0, 0.0, 0.001),
            ("b", "bposd", "measured", 500, 0.6, 0.58, 0.62), ("b", "tesseract", "measured", 400, 0.7, 0.68, 0.72),
            ("c", "bposd", "timeout", math.nan, math.nan, math.nan, math.nan)]
    df = pd.DataFrame(rows, columns=["circuit_key", "decoder", "status", "errors", "ler", "ler_low", "ler_high"])
    labels = circuit_labels(df)
    assert list(labels.index) == ["a", "b"]
    assert labels.loc["a"].best_ler == 0.001 and labels.loc["a"].best_status == "upper bound"
    assert labels.loc["b"].above and not labels.loc["a"].above
    reg = regret_rows(df)
    assert set(reg.circuit_key) == {"b"}
    assert reg.set_index("decoder").regret.to_dict() == pytest.approx({"bposd": 0.0, "tesseract": math.log10(0.7 / 0.6)})


def test_best_ler_is_the_cpu_decoders():
    """A GPU-only decoder neither sets the best LER nor the regret reference; its own regret may be negative"""
    rows = [("a", "bposd", "measured", 200, 0.02, 0.018, 0.022), ("a", "tesseract", "measured", 100, 0.01, 0.009, 0.011),
            ("a", "tcbp_jobs_sc_gpu", "measured", 100, 0.005, 0.004, 0.006),
            ("b", "tcbp_jobs_sc_gpu", "measured", 100, 0.003, 0.002, 0.004),  # no CPU decode: no label, no regret
            ("c", "bposd", "measured", 100, 0.04, 0.03, 0.05), ("c", "tcbp_jobs_sc_gpu", "measured", 100, 0.08, 0.07, 0.09)]
    df = pd.DataFrame(rows, columns=["circuit_key", "decoder", "status", "errors", "ler", "ler_low", "ler_high"])
    labels = circuit_labels(df)
    assert list(labels.index) == ["a", "c"] and labels.loc["a"].best_ler == 0.01
    reg = regret_rows(df).set_index(["circuit_key", "decoder"]).regret
    assert set(reg.index.get_level_values(0)) == {"a", "c"}
    assert reg[("a", "tesseract")] == 0.0 and reg[("a", "bposd")] == pytest.approx(math.log10(2))
    assert reg[("a", "tcbp_jobs_sc_gpu")] == pytest.approx(math.log10(0.5))
    assert reg[("c", "tcbp_jobs_sc_gpu")] == pytest.approx(math.log10(2))


def test_features_used_are_those_present_and_filled(bundle):
    assert bundle.features == ["detectors", "mechanisms", "error_mass", "det_fire_mean", "decomposable"]
    assert bundle.meta["decoders"]["time"] == ["bposd", "mwpm", "tesseract"]
    assert bundle.decoders() == ["mwpm", "bposd", "tesseract"]


def test_prediction_columns_and_consistency(fresh):
    features, pred = fresh
    assert list(pred.columns) == ["circuit_key", "decoder", "p_above", "ler_q10", "ler_q50", "ler_q90", "regret_q50",
                                  "regret_q70", "regret_q80", "regret_q90", "ler_decoder_q50", "ms_q10", "ms_q50", "ms_q90", "p_applicable", "applicable",
                                  "outside_training", "device"]
    assert len(pred) == 3 * len(features)
    assert (pred.ler_q10 <= pred.ler_q50).all() and (pred.ler_q50 <= pred.ler_q90).all()
    assert (pred.ms_q10 <= pred.ms_q50).all() and (pred.ms_q50 <= pred.ms_q90).all()
    assert (pred.regret_q50 >= 1).all()
    assert np.allclose(pred.ler_decoder_q50, pred.ler_q50 * pred.regret_q50)
    mwpm = pred[pred.decoder == "mwpm"].set_index("circuit_key").applicable
    assert (mwpm == features.set_index("circuit_key").decomposable.astype(bool)).all()
    assert pred[pred.decoder != "mwpm"].applicable.all()


def test_ler_and_regime_are_recovered(fresh):
    features, pred = fresh
    per_circuit = pred.groupby("circuit_key", sort=False).first().loc[features.circuit_key]
    truth = np.log10(true_ler(features.det_fire_mean.to_numpy()))
    err = np.abs(np.log10(per_circuit.ler_q50.to_numpy()) - truth)
    assert np.median(err) < 0.2
    assert pd.Series(np.log10(per_circuit.ler_q50.to_numpy())).corr(pd.Series(truth), method="spearman") > 0.95
    above = true_ler(features.det_fire_mean.to_numpy()) > 0.5
    assert np.mean((per_circuit.p_above.to_numpy() > 0.5) == above) > 0.9


def test_regret_and_time_are_recovered(fresh):
    features, pred = fresh
    regret = pred.groupby("decoder").regret_q50.median()
    for decoder, factor in REGRET.items():
        assert abs(math.log10(regret[decoder] / factor)) < 0.08
    mechanisms = pred.circuit_key.map(features.set_index("circuit_key").mechanisms)
    for decoder in TIME:
        s = pred.decoder == decoder
        err = np.abs(np.log10(pred.ms_q50[s].to_numpy()) - np.log10(true_ms(decoder, mechanisms[s].to_numpy())))
        assert np.median(err) < 0.15
    # Tesseract is faster than BP-OSD on small circuits (true crossover at 1e4 mechanisms), slower on large ones
    wide = pred.pivot(index="circuit_key", columns="decoder", values="ms_q50")
    size = features.set_index("circuit_key").mechanisms.loc[wide.index]
    assert (wide.tesseract < wide.bposd)[size < 1e3].mean() > 0.9
    assert (wide.tesseract > wide.bposd)[size > 5e4].mean() > 0.9


def test_predict_accepts_a_dict_and_missing_columns_and_unknown_decoders(bundle):
    one = bundle.predict({"mechanisms": 1e3, "det_fire_mean": 0.01, "decomposable": 0}, decoders=["bposd", "relay_bp"])
    assert list(one.decoder) == ["bposd", "relay_bp"]
    assert one.ms_q50.iloc[0] > 0 and math.isnan(one.ms_q50.iloc[1]) and math.isnan(one.ler_decoder_q50.iloc[1])
    assert one.circuit_key.iloc[0] == 0


def test_timeouts_are_censored_not_dropped():
    bound = 300.0
    table = synthetic_table(timeout_ms=bound)
    assert (table.status == "timeout").sum() > 20
    big = synthetic_features(40, seed=11).assign(mechanisms=1e5, detectors=1e4)
    for parametric in (False, True):
        censored = train(table, parametric=parametric)
        dropped = train(table[table.status != "timeout"], parametric=parametric)
        assert censored.meta["training"]["time_censored"] == (table.status == "timeout").sum()
        ms = {name: b.predict(big, ["tesseract"]).ms_q50.median() for name, b in (("censored", censored), ("dropped", dropped))}
        assert ms["censored"] >= 0.9 * bound
        if parametric:
            # The time law extrapolates past the timeouts either way
            assert abs(math.log10(ms["censored"] / true_ms("tesseract", 1e5))) < 0.3
        else:
            assert ms["censored"] > ms["dropped"]


def test_time_law_extrapolates_beyond_the_largest_circuit():
    small = synthetic_table()
    small = small[small.mechanisms < 1e4]
    huge = synthetic_features(40, seed=12).assign(mechanisms=1e6, detectors=1e5)
    for parametric, limit in ((True, 0.3), (False, None)):
        pred = train(small, parametric=parametric).predict(huge)
        for decoder in TIME:
            err = abs(np.log10(pred[pred.decoder == decoder].ms_q50.median() / true_ms(decoder, 1e6)))
            if parametric:
                assert err < limit
            else:
                assert err > 1  # the trees stay at the edge of the training data, 100x off and more


def distance_table(distances, circuits_per_distance=30, seed=0):
    """Circuits below threshold whose LER is 0.1 (p / 0.01)^(d / 2), p the error mass per detector"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in distances:
        for i in range(circuits_per_distance):
            p = 10 ** rng.uniform(-3.3, -2.5)
            ler = 0.1 * (p / 0.01) ** (d / 2) * 10 ** rng.normal(0, 0.05)
            shots = int(2000 / ler)
            errors = int(round(ler * shots))
            low, high = wilson(errors, shots)
            rows.append({"circuit_key": f"d{d}/c{i}", "code": f"code{i % 6}", "decoder": "bposd", "status": "measured",
                         "shots": shots, "errors": errors, "ler": errors / shots, "ler_low": low, "ler_high": high,
                         "ms_per_shot": 1.0, "code_distance": float(d), "error_mass_per_detector": p,
                         "detectors": 10.0 * d ** 3, "mechanisms": 100.0 * d ** 3, "det_fire_mean": 4 * p})
    return pd.DataFrame(rows).reindex(columns=[*rows[0], "timeout_s"])


def test_ler_law_extrapolates_to_larger_distances():
    bundle = train(distance_table([3, 5, 7]))
    assert bundle.meta["laws"]["ler"]["ler"] is not None
    assert "code_distance" not in bundle.features and bundle.meta["ranges"]["code_distance"] == [3, 7]
    test = circuit_features(distance_table([11, 15], seed=1)).reset_index()
    truth = np.log10(distance_table([11, 15], seed=1).ler.to_numpy())
    error = lambda pred: np.median(np.abs(np.log10(pred.ler_q50.to_numpy()) - truth))
    assert error(bundle.predict(test, ["bposd"])) < 0.3
    assert error(train(distance_table([3, 5, 7]), parametric=False).predict(test, ["bposd"])) > 1
    # Without the code distance, the law without it: no longer the distance scaling
    assert error(bundle.predict(test.drop(columns="code_distance"), ["bposd"])) > 1
    assert "code_distance 11 (trained on 3-7)" in bundle.predict(test.iloc[:1], ["bposd"]).outside_training.iloc[0]


def test_ler_law_is_not_used_above_threshold():
    # Trees that predict an LER near 0.5 keep it, whatever the law says
    bundle = train(synthetic_table())
    model = bundle.models["ler"]
    assert model.law_weight(np.log10([0.5, 0.2, 0.02, 0.001])).tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0])
    above = synthetic_features(40, seed=13).assign(det_fire_mean=0.3)
    assert (bundle.predict(above).ler_q50 > 0.3).all()


def test_save_load_round_trip(bundle, fresh, tmp_path):
    features, pred = fresh
    bundle.meta["metrics"] = {"regime": {"accuracy": np.float64(0.9)}}
    bundle.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["features"] == bundle.features and meta["quantiles"] == [0.1, 0.5, 0.9]
    assert meta["metrics"]["regime"]["accuracy"] == 0.9 and "sklearn_version" in meta
    loaded = ModelBundle.load(tmp_path)
    pd.testing.assert_frame_equal(loaded.predict(features), pred)


def test_load_warns_on_another_sklearn_version(bundle, tmp_path):
    bundle.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    meta["sklearn_version"] = "0.0"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.warns(UserWarning, match="scikit-learn 0.0"):
        ModelBundle.load(tmp_path)


def test_load_refuses_models_of_another_version(bundle, tmp_path):
    bundle.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    del meta["model_version"]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="version 1"):
        ModelBundle.load(tmp_path)


def test_trains_on_the_committed_dataset(tmp_path):
    """The training table built from ECCentric's sweep table and the committed feature store"""
    from qec_matchmaker.cli import _ECCENTRIC_RESULTS, main
    if not os.path.exists(_ECCENTRIC_RESULTS):
        pytest.skip("not inside the ECCentric repository")
    main(["ingest", "--out", str(tmp_path)])
    from qec_matchmaker.dataset import load_dataset
    df, manifest = load_dataset(str(tmp_path))
    assert manifest["rows"] > 30000
    bundle = train(df, manifest=manifest)
    assert bundle.meta["manifest"]["rows"] == len(df)
    # Saved models must load under NumPy 1 too (ECCentric's environment): no NumPy generators in the pickle
    bundle.save(str(tmp_path / "model"))
    import joblib
    loaded = joblib.load(tmp_path / "model" / "models.joblib")
    found = []

    seen = set()

    def walk(o):
        if id(o) in seen or isinstance(o, (np.ndarray, str, bytes, int, float)):
            return
        seen.add(id(o))
        if isinstance(o, np.random.Generator):
            found.append(o)
        for c in (o.values() if isinstance(o, dict) else o if isinstance(o, (list, tuple))
                  else vars(o).values() if hasattr(o, "__dict__") else ()):
            walk(c)
    walk(loaded)
    assert not found
    for column in ("code", "family", "backend", "slice", "error_type"):
        assert column not in bundle.features
    pred = bundle.predict(circuit_features(df).reset_index())
    labels = circuit_labels(df)
    p_above = pred.groupby("circuit_key").p_above.first().loc[labels.index]
    assert np.mean((p_above > 0.5) == labels.above) > 0.8
    ler = pred.groupby("circuit_key").ler_q50.first().loc[labels.index[labels.best_status == "measured"]]
    truth = np.log10(labels.best_ler[labels.best_status == "measured"].clip(1e-8, 1))
    assert pd.Series(np.log10(ler.to_numpy())).corr(pd.Series(truth.to_numpy()), method="spearman") > 0.8


def test_conformal_calibration_widens_the_intervals(bundle):
    calibrated = train(synthetic_table(), calibrate=True, calibration_folds=3)
    conformal = calibrated.meta["conformal"]
    assert conformal["ler"] >= 0 and conformal["time"] and all(v >= 0 for v in conformal["time"].values())
    features = synthetic_features(40, seed=3)
    plain, wide = bundle.predict(features), calibrated.predict(features)
    assert (wide.ler_q10 <= plain.ler_q10 * (1 + 1e-9)).all() and (wide.ler_q90 >= plain.ler_q90 * (1 - 1e-9)).all()
    assert (wide.ler_q50 == plain.ler_q50).all()


def test_predictions_name_features_outside_the_training_range(bundle):
    inside = synthetic_features(1, seed=5).iloc[0].to_dict()
    assert bundle.outside_training(inside) == []
    far = {**inside, "mechanisms": 1e12}
    assert bundle.outside_training(far)[0].startswith("mechanisms 1e+12")
    assert bundle.predict(far).outside_training.iloc[0].startswith("mechanisms")


def test_applicability_of_gari_is_learned_from_its_refusals():
    # GARI refuses the circuits with many mechanisms per detector here (a stand-in for the structure it needs);
    # GARI++ shares GARI's model, other decoders keep their rules
    table = synthetic_table()
    gari = []
    for key, f in table.groupby("circuit_key").first().iterrows():
        refused = f.mechanisms > 3000
        gari.append({**f.to_dict(), "circuit_key": key, "decoder": "gari",
                     **({"status": "decoder not applicable"} if refused else
                        {"status": "measured", "shots": 1000, "errors": 100, "ler": 0.1, "ms_per_shot": 0.01})})
    model = train(pd.concat([table, pd.DataFrame(gari)], ignore_index=True))
    assert model.meta["applicability"]["gari"]["refused"] > 0
    features = synthetic_features(120, seed=7)
    pred = model.predict(features, decoders=["gari", "gari_pp", "bposd"])
    many = features.set_index("circuit_key").mechanisms > 3000
    for decoder in ("gari", "gari_pp"):
        p = pred[pred.decoder == decoder].set_index("circuit_key")
        assert ((p.applicable.astype(bool)) == ~many.loc[p.index]).mean() > 0.9
    assert pred[pred.decoder == "bposd"].p_applicable.isna().all()
    assert pred[pred.decoder == "bposd"].applicable.astype(bool).all()
