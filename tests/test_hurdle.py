"""Tests for runoffwatch.hurdle: the hurdle (two-part) runoff model tested against the current one.

No real data: small synthetic feature tables, the same as in test_models_whatif.py.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from runoffwatch import hurdle, models
from runoffwatch.__main__ import TEST_ONLY_REFUSED, main, parse_args
from runoffwatch.features import build_feature_table
from runoffwatch.paths import DATASETS
from test_models_whatif import _synthetic_interim, _varied_copies


@pytest.fixture(scope="module")
def varied_cv(tmp_path_factory):
    """A small varied feature table (fields with copies), with `yearly_cv` and `hurdle_cv` run on it."""
    root = tmp_path_factory.mktemp("hurdle")
    _synthetic_interim(root / "fixed", n_files=12, seed=4)
    _varied_copies(root / "fixed", root / "varied")
    features = root / "features.parquet"
    build_feature_table([root / "fixed", root / "varied"], features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = models.yearly_cv(features, results=root / "cv", figures=root / "cv", rounds=10)
        seen = []
        h = hurdle.hurdle_cv(features, root / "hurdle", rounds=10, progress=seen.append)
    return {"root": root, "features": features, "cv": cv, "hurdle": h, "progress": seen}


# --------------------------------------------------------------------------- #
# The folds are those of yearly_cv
# --------------------------------------------------------------------------- #
class _Stop(Exception):
    pass


def test_yearly_cv_takes_its_folds_from_the_shared_helper(varied_cv, monkeypatch, tmp_path):
    calls = []
    real = models.cv_folds
    monkeypatch.setattr(models, "cv_folds", lambda *a: calls.append(a) or real(*a))

    def stop(*a):
        raise _Stop

    monkeypatch.setattr(models, "_fit_models", stop)
    with pytest.raises(_Stop):
        models.yearly_cv(varied_cv["features"], results=tmp_path, figures=tmp_path, rounds=1)
    assert len(calls) == 1 and calls[0][2] == varied_cv["cv"]["held_out_years"]


def test_cv_folds_by_hand():
    files = np.array(["train", "val", "test", "train", "test", "train"])
    year = np.array([1990, 1990, 1990, 1991, 1991, 1992])
    folds = list(models.cv_folds(files, year, [1990, 1991, 1992]))
    assert [f[0] for f in folds] == [1990, 1991, 1992]
    y, tr, va, te = folds[0]           # hold out 1990, stop on 1991, train on 1992
    assert tr.tolist() == [False, False, False, False, False, True]
    assert va.tolist() == [False, False, False, True, False, False]       # every file except the test files
    assert te.tolist() == [False, False, True, False, False, False]
    y, tr, va, te = folds[2]           # the last year stops on the first
    assert va.tolist() == [True, True, False, False, False, False] and te.tolist() == [False] * 6


def test_hurdle_folds_are_those_of_yearly_cv(varied_cv):
    """Same held-out years, same rows in each fold (counted run by run), as in the full table read by yearly_cv."""
    full = models.load_features(varied_cv["features"])
    files, year = models.cv_keys(full["met_hash"], full["date"])
    years = models.cv_years(year, full["pest_clean"].to_numpy())
    t, h_files, h_year, h_years = hurdle.read_runoff_rows(varied_cv["features"], batch_rows=5_000)   # several batches
    assert h_years == years == varied_cv["cv"]["held_out_years"] == varied_cv["hurdle"]["settings"]["held_out_years_all"]
    water, h_water = full["water_row"].to_numpy(), t["water_row"].to_numpy()
    runs = lambda tab, m: tab.loc[m, "run"].astype(str).value_counts().sort_index()   # noqa: E731
    for (y, tr, va, te), (hy, htr, hva, hte) in zip(models.cv_folds(files, year, years),
                                                    models.cv_folds(h_files, h_year, h_years)):
        assert y == hy
        pd.testing.assert_series_equal(runs(full, tr & water), runs(t, htr & h_water))
        pd.testing.assert_series_equal(runs(full, va & water), runs(t, hva & h_water))
        pd.testing.assert_series_equal(runs(full, te), runs(t, hte))
    assert t["rain_mm"].dtype == np.float32 and "pest_clean" not in t.columns


def test_baseline_reproduces_the_runoff_scores_of_yearly_cv(varied_cv):
    """The current model retrained in each fold gives the same daily R2 as `train --cv`: same rows, same model."""
    by_year = pd.read_csv(varied_cv["root"] / "cv" / "cv_by_year.csv", index_col="test_year")
    h = pd.read_csv(varied_cv["root"] / "hurdle" / hurdle.OUT_CSV, index_col="year")
    assert list(h.index) == list(by_year.index)
    np.testing.assert_allclose(h["baseline__r2_daily"], by_year["runoff_r2"], atol=6e-5)
    np.testing.assert_array_equal(h["rain_days"], by_year["rain_days"])
    lo, hi = varied_cv["cv"]["range_over_years"]["runoff_r2"]
    r2 = [v["baseline"]["r2_daily"] for v in varied_cv["hurdle"]["by_year"].values()]
    assert min(r2) == pytest.approx(lo, abs=1e-12) and max(r2) == pytest.approx(hi, abs=1e-12)


# --------------------------------------------------------------------------- #
# Prediction, scores and verdict by hand
# --------------------------------------------------------------------------- #
def test_hurdle_prediction_by_hand():
    expected, hard = hurdle.hurdle_predict([0.0, 0.2, 0.5, 0.9], [3.0, 2.0, 4.0, 1.0])
    np.testing.assert_allclose(expected, [0.0, 0.4, 2.0, 0.9])
    np.testing.assert_allclose(hard, [0.0, 0.0, 4.0, 1.0])            # p = 0.5 counts as runoff


def test_runoff_scores_by_hand():
    y = [0.0, 0.0, 0.005, 1.0, 2.0]               # three days without runoff (<= 0.01 mm), two with
    p = [0.02, 0.2, 0.0, 1.5, 2.0]
    s = hurdle.runoff_scores(y, p, ["a", "a", "b", "b", "b"], threshold_mm=0.01)
    assert s["dry_days"] == 3 and s["wet_days"] == 2
    assert s["dry_share_pred_above_0.01mm"] == pytest.approx(2 / 3)
    assert s["dry_share_pred_above_0.1mm"] == pytest.approx(1 / 3)
    assert s["dry_mean_pred_mm"] == pytest.approx(0.22 / 3)
    assert s["wet_r2"] == pytest.approx(0.5)              # mean 1.5: total 0.5, error 0.25
    assert s["wet_median_rel_error"] == pytest.approx(0.25)    # 0.5 and 0
    assert s["total_pred_over_true"] == pytest.approx(3.72 / 3.005)
    assert s["rmse_mm"] == pytest.approx(np.sqrt((0.02**2 + 0.2**2 + 0.005**2 + 0.25) / 5))
    # run totals: a 0 -> 0.22, b 3.005 -> 3.5
    assert s["r2_run_totals"] == pytest.approx(1 - (0.22**2 + 0.495**2) / (2 * 1.5025**2))


@pytest.mark.parametrize("gain, worse, answer", [
    (0.003, 2, "hurdle better"),
    (0.003, 3, "no clear gain"),      # better pooled, but worse in too many years
    (0.0015, 0, "no clear gain"),     # better in every year, but too little
    (-0.01, 0, "no clear gain"),
])
def test_verdict_rule(gain, worse, answer):
    years = {1991 + i: {"baseline": 0.9, "hurdle_expected": 0.89 if i < worse else 0.91} for i in range(9)}
    v = hurdle.verdict({"baseline": 0.95, "hurdle_expected": 0.95 + gain}, years)
    assert v["verdict"] == answer
    assert len(v["years_worse"]) == worse and v["years_compared"] == 9


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def test_output_files_and_nothing_else(varied_cv):
    out = varied_cv["root"] / "hurdle"
    assert sorted(p.name for p in out.iterdir()) == sorted([hurdle.OUT_JSON, hurdle.OUT_CSV])
    saved = json.loads((out / hurdle.OUT_JSON).read_text())
    h = varied_cv["hurdle"]
    assert saved["verdict"] in ("hurdle better", "no clear gain") and saved["verdict"] == h["verdict"]
    assert saved["trial_run"] is False and saved["settings"]["threshold_mm"] == hurdle.THRESHOLD_MM
    assert set(saved["pooled"]) == set(hurdle.MODELS)
    cv_years = pd.read_csv(varied_cv["root"] / "cv" / "cv_by_year.csv")
    assert saved["rows_scored"] == cv_years["rain_days"].sum()      # every held-out rain day, as the yearly runoff R2
    assert set(saved["train_minutes"]) == {"baseline", "hurdle"}
    by_year = pd.read_csv(out / hurdle.OUT_CSV, index_col="year")
    assert list(by_year.index) == h["settings"]["held_out_years_all"]
    for col in ("hurdle_hard__dry_share_pred_above_0.1mm", "hurdle_expected__wet_median_rel_error",
                "train_minutes_hurdle", "trees_classifier"):
        assert col in by_year.columns
    assert (by_year["hurdle_hard__dry_share_pred_above_0.01mm"] <= 1).all()
    assert any("year 1991" in line for line in varied_cv["progress"])          # progress for each year
    assert "VERDICT:" in "\n".join(hurdle.summary_lines(h))


def test_trial_on_some_years_and_some_fields(varied_cv, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = hurdle.hurdle_cv(varied_cv["features"], tmp_path, years=[1998, 1993], sample=0.5, rounds=5,
                             progress=lambda s: None)
    assert m["trial_run"] is True and m["settings"]["years_run"] == [1993, 1998]
    assert list(m["by_year"]) == [1993, 1998]
    assert 0 < m["rows_scored"] < varied_cv["hurdle"]["rows_scored"]
    assert "NOTE:" in "\n".join(hurdle.summary_lines(m))
    with pytest.raises(ValueError, match="not held out"):
        hurdle.hurdle_cv(varied_cv["features"], tmp_path, years=[2005], rounds=5, progress=lambda s: None)


def test_sample_keeps_whole_fields_and_is_always_the_same():
    names = pd.Series([f"run_{i:07d}_grid_{i:06d}" for i in range(400)] * 3)
    a, b = hurdle._sample_mask(names, 0.2), hurdle._sample_mask(names, 0.2)
    assert (a == b).all() and 0.1 < a.mean() < 0.3
    assert (a[:400] == a[400:800]).all()              # all rows of a field, or none


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def test_cli_defaults_and_refusal():
    v = DATASETS["varied"]
    a = parse_args(["--dataset", "varied", "hurdle"])
    assert (a.features, a.results, a.years, a.sample, a.rounds) == (v["features"], v["results"], None, None, 1500)
    assert a.results == "docs/results/varied"
    a = parse_args(["--dataset", "varied", "hurdle", "--years", "1993", "1998", "--sample", "0.2", "--rounds", "50"])
    assert (a.years, a.sample, a.rounds) == ([1993, 1998], 0.2, 50)
    assert "hurdle" in TEST_ONLY_REFUSED
    with pytest.raises(SystemExit, match="only for testing the frozen models"):
        parse_args(["--dataset", "dosecheck", "hurdle"])
    for bad in (["--sample", "0"], ["--sample", "1.5"], ["--rounds", "0"]):
        with pytest.raises(SystemExit):
            parse_args(["hurdle", *bad])


def test_cli_missing_feature_table_names_the_commands(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["--dataset", "varied", "hurdle", "--features", str(tmp_path / "none.parquet")])
    msg = e.value.code
    assert isinstance(msg, str) and "not found" in msg and "Traceback" not in msg
    for cmd in ("inventory", "qc", "audit", "features"):
        assert cmd in msg


def test_cli_passes_the_options_and_prints_the_verdict(tmp_path, monkeypatch, capsys):
    features = tmp_path / "f.parquet"
    features.write_text("x")
    seen = {}

    def fake(features_path, results_dir, **kw):
        seen.update(features=features_path, results=results_dir, **kw)
        return {"pooled": {k: {} for k in hurdle.MODELS}, "by_year": {}, "train_minutes": {"baseline": 1, "hurdle": 2},
                "verdict": "no clear gain", "trial_run": True, "trial_note": "trial", "total_minutes": 3.0,
                "verdict_detail": {"pooled_r2_gain": 0.0, "years_worse": [], "years_compared": 2}}
    monkeypatch.setattr(hurdle, "hurdle_cv", fake)
    monkeypatch.setattr(hurdle, "summary_lines", lambda m: [f"VERDICT: {m['verdict']}"])
    assert main(["--dataset", "varied", "hurdle", "--features", str(features), "--results", str(tmp_path / "r"),
                 "--years", "1993", "1998", "--sample", "0.2", "--rounds", "7"]) == 0
    assert seen["years"] == [1993, 1998] and seen["sample"] == 0.2 and seen["rounds"] == 7
    assert seen["threshold_mm"] == hurdle.THRESHOLD_MM and seen["results"] == str(tmp_path / "r")
    assert "VERDICT: no clear gain" in capsys.readouterr().out


def test_cli_unknown_year_is_a_plain_message(varied_cv, tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["hurdle", "--features", str(varied_cv["features"]), "--results", str(tmp_path), "--years", "2005",
              "--rounds", "2"])
    assert "not held out" in e.value.code and "Traceback" not in e.value.code
