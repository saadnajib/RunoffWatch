"""Tests for runoffwatch/spraycheck.py: the app's spray-day verdict scored against PRZM's own verdict.

All data here is made up by hand (no network, no real simulation data)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from runoffwatch import spraycheck as sc
from runoffwatch.whatif import window_length

SPRAY = pd.Timestamp("1992-03-01")
# run: list of (day after spraying, rain mm, PRZM g/ha, copy g/ha); 2.4 kg/ha, limit 0.1 % = 2.4 g/ha, Caution from 1.2
HAND = {
    "r1_dangerous": [(2, 25, 3.0, 0.5)],
    "r2_costly":    [(1, 12, 0.2, 2.5)],
    "r3_caution":   [(3, 15, 1.5, 1.3)],
    "r4_dry":       [],                                   # no rain day in the window
    "r5_edge":      [(6, 30, 2.4, 2.3996)],               # PRZM exactly at the limit; the copy rounds to 2.400
    "r6_wet_day0":  [(0, 6, 0.0, 0.0)],                   # 6 mm on the spray day, no loss
}


def make_case(cases, spray=SPRAY, dose=2.4, later=30):
    """Feature rows and prediction rows for sprayings given as {run: [(day, rain, PRZM, copy), ...]}.
    A run's value may also be a dict with keys days, spray, dose, clean, later, predict (False: no prediction rows)."""
    F, P = [], []
    for run, spec in cases.items():
        spec = spec if isinstance(spec, dict) else {"days": spec}
        s, d = pd.Timestamp(spec.get("spray", spray)), spec.get("dose", dose)
        days = list(spec["days"]) + ([(spec.get("later", later), 2, 0.0, 0.0)] if spec.get("later", later) else [])
        for day, rain, przm, copy in days:
            date = s + pd.Timedelta(days=day)
            F.append({"run": run, "date": date, "days_since_app": float(day), "pest_clean": spec.get("clean", True),
                      "rain_mm": float(rain), "app_rate_kgha": d})
            if spec.get("predict", True) and (day, rain) not in spec.get("unscored", []):
                P.append({"year": 1992, "date": date, "run": run, "loss_gha": przm, "loss_pred": copy})
    return pd.DataFrame(F), pd.DataFrame(P)


def run_check(tmp_path, cases, meta=None, years=None, **kw):
    F, P = make_case(cases)
    if years is not None:
        P["year"] = years
    F.to_parquet(tmp_path / "f.parquet")
    seasons, windows = sc.season_table(tmp_path / "f.parquet", P["run"].unique(), 7, batch_rows=3)
    return sc.check_spray_verdicts(P, seasons, windows, meta, **kw)


def table3(h):
    return [[h["copy_vs_przm"][f"copy {p}"][f"PRZM {t}"] for t in sc.VERDICTS] for p in sc.VERDICTS]


def test_window_length_is_the_spray_day_plus_the_days_after_it():
    assert window_length(7) == 8 and window_length(3) == 4


# copy (rows) x PRZM (columns): OK, Caution, Avoid. N = 5 counts days 0-5 (r5 at day 6 is outside), N = 7 days 0-7.
HAND_TABLES = {
    (5, "without"): [[3, 0, 1], [0, 1, 0], [1, 0, 0]],
    (7, "without"): [[2, 0, 1], [0, 1, 1], [1, 0, 0]],
    (5, "with"):    [[2, 0, 1], [0, 1, 0], [2, 0, 0]],
    (7, "with"):    [[1, 0, 1], [0, 1, 1], [2, 0, 0]],
}


def test_hand_case(tmp_path):
    summary, table, ev = run_check(tmp_path, HAND, horizons=(5, 7), limits_pct=(0.1,))
    assert summary["events"]["sprayings_of_scored_runs"] == 6
    for (n, rule), want in HAND_TABLES.items():
        h = sc.headline_entry(summary, n, 0.1, rule)
        assert h["events"] == 6
        assert table3(h) == want, (n, rule)
        c = h["methods"]["copy"]
        assert c["dangerous"] == 1                                         # r1: copy OK, PRZM Avoid
        assert c["said_ok"] == want[0][0] + want[0][1] + want[0][2]
        assert c["costly"] == want[2][0] and c["said_avoid"] == sum(want[2])
        assert c["dangerous_share_of_ok"] == pytest.approx(1 / c["said_ok"])
    # the CSV table holds the same numbers
    row = table[(table.rule_5mm == "without") & (table.horizon_days == 7) & (table.group_kind == "all")
                & (table.method == "copy")].iloc[0]
    assert (row["OK_vs_przm_Avoid"], row["Caution_vs_przm_Avoid"], row["Avoid_vs_przm_OK"]) == (1, 1, 1)
    assert set(table["method"]) == set(sc.METHODS)
    assert set(table["group_kind"]) == {"all", "season", "year"}
    json.dumps(summary)


def test_a_loss_on_the_last_day_of_the_window_counts(tmp_path):
    """Day N is inside the window (the spray day plus N days), day N + 1 is not."""
    summary, _, _ = run_check(tmp_path, {"day7": [(7, 20, 3.0, 3.0)], "day4": [(4, 20, 3.0, 3.0)]},
                              horizons=(3, 4, 6, 7), limits_pct=(0.1,))
    avoid = {n: sc.headline_entry(summary, n, 0.1, "without")["methods"]["copy"]["Avoid_vs_przm_Avoid"]
             for n in (3, 4, 6, 7)}
    assert avoid == {3: 0, 4: 1, 6: 1, 7: 2}


def test_exclusions(tmp_path):
    cases = {
        "ok": [(2, 10, 0.0, 0.0)],
        "not_clean": {"days": [(2, 10, 0.0, 0.0)], "clean": False},
        "ends": {"days": [(2, 10, 0.0, 0.0)], "later": None},                  # the run stops after day 2
        "other_year": {"days": [(2, 10, 0.0, 0.0)], "spray": "1993-03-10"},
        "crosses_1_march": {"days": [(2, 10, 0.0, 0.0)], "spray": "1993-02-25"},   # window ends in 1993
        "row_missing": {"days": [(2, 10, 0.0, 0.0), (3, 8, 0.0, 0.0)], "unscored": [(3, 8)]},
        "june": {"days": [(2, 10, 0.0, 0.0)], "spray": "1992-06-01"},          # outside Feb-Apr (models of 1 March)
    }
    F, P = make_case(cases)
    P["year"] = 1992                                       # only 1992 was scored
    other = pd.DataFrame([{"run": "never_scored", "date": SPRAY, "days_since_app": 0.0, "pest_clean": True,
                           "rain_mm": 3.0, "app_rate_kgha": 2.4}])
    pd.concat([F, other]).to_parquet(tmp_path / "f.parquet")
    seasons, windows = sc.season_table(tmp_path / "f.parquet", P["run"].unique(), 7, batch_rows=4)
    assert "never_scored" not in set(seasons["run"])                       # runs without predictions are not read
    summary, _, ev = sc.check_spray_verdicts(P, seasons, windows, None, horizons=(7,), limits_pct=(0.1,))
    reason = dict(zip(ev["run"], ev["excluded_7"]))
    assert reason == {"ok": "", "not_clean": "not_clean", "ends": "simulation_ends", "other_year": "year_not_scored",
                      "crosses_1_march": "year_not_scored", "row_missing": "rows_missing", "june": "outside_season"}
    counts = summary["events"]["by_horizon"]["7"]
    assert counts["scored"] == 1 and counts["left_out_year_not_scored"] == 2
    assert sc.headline_entry(summary, 7, 0.1)["events"] == 1
    # with a meta file that knows June, the June spraying is scored
    meta = {"trained_on": {"spray_days_seen": [60, 61, 153, 154]}}
    _, _, ev = sc.check_spray_verdicts(P, seasons, windows, meta, horizons=(7,), limits_pct=(0.1,))
    assert dict(zip(ev["run"], ev["excluded_7"]))["june"] == ""


def test_the_limit_follows_the_dose(tmp_path):
    """The same 0.3 g/ha is a high-loss day at 0.24 kg/ha (limit 0.24 g/ha) and nothing at 2.4 kg/ha (2.4 g/ha)."""
    cases = {"low": {"days": [(1, 20, 0.3, 0.3)], "dose": 0.24}, "high": {"days": [(1, 20, 0.3, 0.3)], "dose": 2.4}}
    summary, _, ev = run_check(tmp_path, cases, horizons=(7,), limits_pct=(0.1,))
    assert dict(zip(ev["run"], ev["dose"])) == {"low": 0.24, "high": 2.4}
    e = ev.reset_index(drop=True)
    F, P = make_case(cases)
    F.to_parquet(tmp_path / "g.parquet")
    _, rows, _ = sc.event_table(P, *sc.season_table(tmp_path / "g.parquet", P["run"].unique(), 7), None, (7,))
    v = dict(zip(e["run"], sc.app_verdicts(e, rows, 7, 0.1, "loss_gha", False)))
    assert v == {"low": "Avoid", "high": "OK"}
    assert table3(sc.headline_entry(summary, 7, 0.1, "without")) == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]


def test_rain_total_rule_leaves_the_year_out():
    """The copy is never wrong here, so X is the largest whole mm below the smallest Avoid rain of the OTHER years."""
    years = np.array([1990] * 3 + [1991] * 3 + [1992] * 3)
    rain = np.array([5, 10, 30, 5, 10, 20, 5, 10, 40], dtype=float)
    przm = np.array(["OK", "OK", "Avoid"] * 3, dtype=object)
    copy = przm.copy()
    out, xs, in_sample = sc.rain_total_rule(rain, years, przm, copy)
    assert not in_sample
    assert xs == {"1990": 19.0, "1991": 29.0, "1992": 19.0}
    # 1991's Avoid at 20 mm is said OK with X = 29 from the other years: the rule did not see its own year
    assert list(out) == ["OK", "OK", "Avoid", "OK", "OK", "OK", "OK", "OK", "Avoid"]
    # the 5 mm rule: a wet spray day is Avoid whatever the total
    wet = np.zeros(9, bool); wet[0] = True
    out, _, _ = sc.rain_total_rule(rain, years, przm, copy, wet)
    assert out[0] == "Avoid"
    # one year only: fitted on that year itself
    _, xs, in_sample = sc.rain_total_rule(rain[:3], years[:3], przm[:3], copy[:3])
    assert in_sample and xs == {"1990": 29.0}


def test_rain_total_rule_matches_a_plain_loop():
    rng = np.random.default_rng(3)
    n = 300
    years = rng.integers(1990, 1995, n)
    rain = rng.gamma(1.5, 15, n).round(1)
    przm = np.where(rain + rng.normal(0, 15, n) > 40, "Avoid", "OK").astype(object)
    copy = np.where(rain + rng.normal(0, 15, n) > 35, "Avoid", "OK").astype(object)
    _, xs, _ = sc.rain_total_rule(rain, years, przm, copy)
    for y in np.unique(years):
        tr = years != y
        target = ((copy[tr] == "OK") & (przm[tr] == "Avoid")).sum() / (copy[tr] == "OK").sum()
        best = None
        for x in sc.RAIN_GRID_MM:
            ok = rain[tr] <= x
            d = ((ok & (przm[tr] == "Avoid")).sum() / ok.sum()) if ok.any() else 0.0
            if d <= target + 1e-12:
                best = float(x)
        assert xs[str(y)] == best


def test_verdict_scores_and_nearly_as_good():
    s = sc.verdict_scores(["OK", "OK", "Avoid", "Caution"], ["Avoid", "OK", "OK", "Avoid"])
    assert (s["said_ok"], s["dangerous"], s["costly"], s["przm_avoid"]) == (2, 1, 1, 2)
    assert s["dangerous_share_of_ok"] == 0.5 and s["przm_avoid_missed_share"] == 0.5 and s["ok_share"] == 0.5
    copy = {"dangerous_share_of_ok": 0.02, "ok_share": 0.60}
    assert sc.nearly_as_good({"dangerous_share_of_ok": 0.029, "ok_share": 0.56}, copy) == (True, False)
    assert sc.nearly_as_good({"dangerous_share_of_ok": 0.02, "ok_share": 0.61}, copy) == (True, True)
    assert sc.nearly_as_good({"dangerous_share_of_ok": 0.04, "ok_share": 0.70}, copy) == (False, False)
    assert sc.nearly_as_good({"dangerous_share_of_ok": 0.01, "ok_share": 0.50}, copy) == (False, False)


def _files(tmp_path, kind="cv"):
    F, P = make_case(HAND)
    feat = tmp_path / "features_x.parquet"
    F.to_parquet(feat)
    pred = tmp_path / f"features_x_{kind}_predictions.parquet"
    P.to_parquet(pred)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "meta.json").write_text(json.dumps({"trained_on": {"spray_days_seen": [60, 61]}}))
    return feat, pred


def test_write_spray_check_files_and_the_row_check(tmp_path):
    feat, pred = _files(tmp_path)
    res = tmp_path / "results"
    res.mkdir()
    (res / "cv_summary.json").write_text(json.dumps({"rows_scored": 11}))
    s = sc.write_spray_check(pred, feat, tmp_path / "models", res)
    assert s["file_kind"] == "held_out_years" and s["rows_check"] == {
        "applies": True, "prediction_rows": 11, "cv_summary_rows_scored": 11, "equal": True}
    assert s["dry_day_loss"]["checked"] is False and "not checked" in s["dry_day_loss"]["note"]
    saved = json.loads((res / sc.OUT_JSON).read_text())
    assert saved["headline"] == json.loads(json.dumps(s["headline"]))
    csv = pd.read_csv(res / sc.OUT_CSV)
    assert len(csv) == 2 * 3 * len(sc.SHARE_OF_DOSE_LIMITS_PCT) * (1 + 1 + 1) * len(sc.METHODS)    # all, season, year
    text = "\n".join(sc.summary_lines(s))
    assert "RAIN-ONLY RULE" in text and "copy (rows) against PRZM" in text and "(equal)" in text


def test_dry_day_loss_from_the_daily_files(tmp_path):
    feat, pred = _files(tmp_path, "check")
    daily = tmp_path / "interim" / "daily"
    daily.mkdir(parents=True)
    idx = pd.date_range("1992-01-01", "1992-12-31")
    F = pd.read_parquet(feat)
    for run, g in F.groupby("run"):
        d = pd.DataFrame({"rain_mm": 0.0, "pest_runoff_gha": 0.0}, index=idx)
        d.loc[pd.DatetimeIndex(g["date"]), "rain_mm"] = g["rain_mm"].to_numpy()
        if run == "r4_dry":                               # snow melt: 3 g/ha on a dry day inside the window
            d.loc[SPRAY + pd.Timedelta(days=4), "pest_runoff_gha"] = 3.0
        d.to_parquet(daily / f"{run}.parquet")
    s = sc.write_spray_check(pred, feat, tmp_path / "models", tmp_path / "res", interim=[tmp_path / "interim"])
    dd = s["dry_day_loss"]
    assert s["file_kind"] == "new_runs" and s["rows_check"]["applies"] is False
    assert dd["checked"] and dd["events_checked"] == 6 and dd["events_with_loss_on_dry_days"] == 1
    assert dd["events_where_a_dry_day_reaches_the_limit"] == 1
    assert dd["przm_verdict_changes"] == {"OK -> Avoid": 1}


def test_pat_rule_uses_the_two_days_before_and_after(tmp_path):
    """FOCUS PAT window: more than 2 mm on any day from 2 days before to 2 days after -> Avoid (reference only)."""
    cases = {
        "p1_wet_before": [],          # 5 mm two days before the spray day (a row of the previous spraying)
        "p2_wet_after": [(2, 3, 0.0, 0.0)],
        "p3_two_mm": [(1, 2, 0.0, 0.0)],     # exactly 2 mm is allowed
        "p4_late": [(3, 9, 0.0, 0.0)],       # day 3 is outside the PAT window
        "p5_dry": [],
        "p6_wet_3_before": [],               # 3 days before: outside the window
    }
    F, P = make_case(cases)
    prev = pd.Timestamp("1991-03-01")
    extra = [("p1_wet_before", SPRAY - pd.Timedelta(days=2), 5.0), ("p6_wet_3_before", SPRAY - pd.Timedelta(days=3), 8.0),
             ("p5_dry", SPRAY - pd.Timedelta(days=1), 1.5)]
    F = pd.concat([pd.DataFrame([{"run": r, "date": d, "days_since_app": float((d - prev).days), "pest_clean": True,
                                  "rain_mm": mm, "app_rate_kgha": 2.4} for r, d, mm in extra]), F], ignore_index=True)
    F.to_parquet(tmp_path / "f.parquet")
    seasons, windows = sc.season_table(tmp_path / "f.parquet", P["run"].unique(), 7, batch_rows=2)
    seasons = seasons[seasons["spray_date"] == SPRAY]          # the earlier sprayings have no window rows
    summary, table, ev = sc.check_spray_verdicts(P, seasons, windows, None, horizons=(7,), limits_pct=(0.1,))
    got = dict(zip(ev["run"], ev["rain_pat_max_mm"]))
    assert got == {"p1_wet_before": 5.0, "p2_wet_after": 3.0, "p3_two_mm": 2.0, "p4_late": 0.0, "p5_dry": 1.5,
                   "p6_wet_3_before": 0.0}
    verdict = dict(zip(ev["run"], sc._pat_rule(ev["rain_pat_max_mm"], np.zeros(len(ev), bool))))
    assert {r for r, v in verdict.items() if v == "Avoid"} == {"p1_wet_before", "p2_wet_after"}
    h = sc.headline_entry(summary, 7, 0.1, "without")
    assert h["methods"]["rain_pat_2mm"]["said_avoid"] == 2
    assert "rain_pat_2mm" in sc.RAIN_METHODS and "FOCUS" in summary["pat_rule"]
    assert set(table["method"]) == set(sc.METHODS)
    # first rows of the runs: p1 and p6 start before the PAT window, the others on or after it
    assert summary["events"]["pat_rule_days_before_not_in_feature_table"] == 4
