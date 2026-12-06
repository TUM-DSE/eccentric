import pandas as pd
import pytest

from qec_matchmaker.recommend import recommend


def predictions(rows, p_above=0.1):
    """One circuit's predictions from (decoder, predicted LER, ms per shot, applicable)"""
    best = 1e-3
    return pd.DataFrame([{"circuit_key": "c", "decoder": d, "p_above": p_above, "ler_q10": best / 3, "ler_q50": best,
                          "ler_q90": best * 3, "regret_q50": ler / best, "regret_q70": ler / best,
                          "regret_q80": ler / best, "regret_q90": ler / best, "ler_decoder_q50": ler, "ms_q10": ms / 2,
                          "ms_q50": ms, "ms_q90": ms * 2, "applicable": ok} for d, ler, ms, ok in rows])


THREE = predictions([("tesseract", 1.0e-3, 100.0, True), ("bposd", 1.2e-3, 10.0, True), ("mwpm", 2.0e-3, 1.0, True)])


def test_accurate_picks_the_lowest_predicted_ler():
    r = recommend(THREE, "accurate")
    assert r.decoder == "tesseract" and r.objective == "accurate" and not r.warnings
    assert r.table.decoder.iloc[0] == "tesseract" and len(r.table) == 3


def test_accurate_breaks_near_ties_by_time():
    near = predictions([("tesseract", 1.0e-3, 100.0, True), ("tcbp_jobs_sc_gpu", 1.005e-3, 0.1, True),
                        ("bposd", 1.2e-3, 0.01, True)])
    r = recommend(near, "accurate")
    assert r.decoder == "tcbp_jobs_sc_gpu" and "within 1.1x" in r.reason  # 0.5% worse, 1000x faster
    assert recommend(near, "accurate", tie=1.0).decoder == "tesseract"
    assert recommend(near, "accurate", tie=1.25).decoder == "bposd"


@pytest.mark.parametrize("tolerance, decoder", [(1.25, "bposd"), (1.1, "tesseract"), (3.0, "mwpm")])
def test_cheapest_within_tolerance(tolerance, decoder):
    r = recommend(THREE, "cheapest", tolerance=tolerance)
    assert r.decoder == decoder and r.table.decoder.iloc[0] == decoder


def test_accurate_is_the_default():
    assert recommend(THREE).decoder == "tesseract"  # bposd's 1.2x is outside the 1.1x tie
    assert recommend(THREE, "cheapest").decoder == "bposd"  # within the 1.5x tolerance


def test_budget():
    assert recommend(THREE, "budget", budget_ms=50).decoder == "bposd"
    assert recommend(THREE, "budget", budget_ms=500).decoder == "tesseract"
    # Per round: 100 ms per shot over 10 rounds fits 10 ms per round
    assert recommend(THREE, "budget", budget_ms=10, rounds=10).decoder == "tesseract"
    assert recommend(THREE, "budget_per_round", budget_ms=1, rounds=10).decoder == "bposd"


def test_budget_nothing_fits_gives_the_fastest_with_a_warning():
    r = recommend(THREE, "budget", budget_ms=0.5)
    assert r.decoder == "mwpm" and any("budget" in w or "fit" in w for w in r.warnings)


def test_above_threshold_gives_the_cheapest_with_a_warning():
    r = recommend(predictions([("tesseract", 0.5, 100.0, True), ("bposd", 0.5, 10.0, True),
                               ("mwpm", 0.5, 1.0, False)], p_above=0.9), "accurate")
    assert r.decoder == "bposd"
    assert any("above threshold" in w for w in r.warnings)


def test_inapplicable_decoders_are_excluded():
    rows = [("chromobius", 0.5e-3, 0.5, False), ("tesseract", 1.0e-3, 100.0, True), ("bposd", 1.2e-3, 10.0, True),
            ("mwpm", 2.0e-3, 1.0, False)]
    assert recommend(predictions(rows), "accurate").decoder == "tesseract"
    r = recommend(predictions(rows), "cheapest", tolerance=3.0)
    assert r.decoder == "bposd" and set(r.table.decoder) == {"tesseract", "bposd"}
    assert recommend(predictions(rows), "budget", budget_ms=0.1).decoder == "bposd"


def test_decoders_without_predictions_are_left_out_with_a_warning():
    p = THREE.copy()
    p.loc[p.decoder == "mwpm", ["ms_q50", "regret_q50", "ler_decoder_q50"]] = float("nan")
    r = recommend(p, "cheapest", tolerance=3.0)
    assert r.decoder == "bposd" and any("mwpm" in w for w in r.warnings)


def test_no_candidate():
    r = recommend(predictions([("mwpm", 1e-3, 1.0, False)]))
    assert r.decoder is None and r.table.empty


def test_bad_arguments():
    with pytest.raises(ValueError):
        recommend(THREE, "fastest")
    with pytest.raises(ValueError):
        recommend(THREE, "budget")
    with pytest.raises(ValueError):
        recommend(THREE, "budget_per_round", budget_ms=1)
    with pytest.raises(ValueError):
        recommend(pd.concat([THREE, THREE.assign(circuit_key="d")]))


def test_cheapest_needs_confidence_in_the_tolerance():
    # bposd's median regret (1.2) is within the 1.25 tolerance, but its 80% quantile (1.5) is not: only a
    # confidence of 0.5 takes it over tesseract
    p = THREE.copy()
    p.loc[p.decoder == "bposd", ["regret_q70", "regret_q80", "regret_q90"]] = 1.5
    assert recommend(p, "cheapest", tolerance=1.25, confidence=0.5).decoder == "bposd"
    assert recommend(p, "cheapest", tolerance=1.25).decoder == "tesseract"
    with pytest.raises(ValueError):
        recommend(p, "cheapest", confidence=0.95)


def test_runtime_pilots_then_commits_switches_or_stops():
    from qec_matchmaker.runtime import Batch, execute
    calls = []

    def decoder(slow=(), error_rate=0.01):
        def decode(d, shots, seconds):
            calls.append((d, shots))
            if shots is None:
                return Batch(10_000, 100, 50.0)
            if d in slow:
                return Batch(0, 0, seconds, False)
            return Batch(shots, round(shots * error_rate), 0.5)
        return decode

    # The pilot of the recommended decoder (bposd, cheapest within the tolerance) finishes: commit to it
    o = execute(THREE, decoder(), "cheapest")
    assert (o.status, o.decoder, o.seconds) == ("decoded", "bposd", 50.0)
    # It does not finish under its cap (10 x 100 shots x 20 ms = 20 s): pay the cap, switch to the next candidate
    o = execute(THREE, decoder(slow={"bposd"}), "cheapest")
    assert (o.status, o.decoder) == ("decoded", "tesseract") and o.seconds == pytest.approx(20.0 + 50.0)
    # The pilot is above threshold, and so is the pilot of the decoder predicted most accurate: stop after both
    o = execute(THREE, decoder(error_rate=0.6), "cheapest")
    assert (o.status, o.seconds) == ("above", 1.0)
    # Predicted above threshold with high probability: nothing runs
    calls.clear()
    assert execute(predictions([("bposd", 0.4, 10.0, True)], p_above=0.95), decoder(), "cheapest").status == "skipped"
    assert not calls


def test_decoders_predicted_to_time_out_are_left_out():
    from qec_matchmaker.models import timeout_bound_ms
    from qec_matchmaker.recommend import MAX_MS
    assert MAX_MS == float(timeout_bound_ms(3 * 3600))
    slow = predictions([("tesseract", 1.0e-3, 2 * MAX_MS, True), ("bposd", 1.2e-3, 10.0, True),
                        ("mwpm", 2.0e-3, 1.0, True)])
    for objective in ("accurate", "cheapest"):
        r = recommend(slow, objective)
        assert r.decoder == "bposd" and "tesseract" not in set(r.table.decoder)
        assert any("likely to time out" in w and "tesseract" in w for w in r.warnings)
    assert recommend(slow, "accurate", max_ms=None).decoder == "tesseract"
    # Every decoder too slow: the fastest, with a warning
    r = recommend(slow, "accurate", max_ms=0.5)
    assert r.decoder == "mwpm" and any("every applicable decoder" in w for w in r.warnings)
