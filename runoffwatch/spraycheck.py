"""How often is the answer of "Should I spray?" wrong? The app's verdict scored against PRZM's own verdict.

For past sprayings in the simulations, the app's rule (OK / Caution / Avoid, `appdata.day_statuses`) is
applied twice: once to the copy's daily losses and once to PRZM's. PRZM's verdict is the truth here.
The weather is the weather that really fell, so errors of a weather forecast are NOT part of this check.

Unit: one spray event = one run and one spray date. The spray date of a feature row is its date minus
`days_since_app`; the day of the year alone (app_doy) is not enough, because the varied runs are sprayed on
another day each year.

Window: the spray day and the N days after it, `whatif.window_length(N)` days, exactly as the app counts
them (`compare_spray_days`). N = 3, 5 and 7 (the app's slider).

Verdict: `appdata.day_statuses` on a table with `high_loss_days` (days at or above the limit,
`models.is_high_loss`, on unrounded values) and `worst_day_loss_gha` (rounded to 0.001 g/ha, as in
`compare_spray_days`), one call per dose because the limit is a share of the dose. The copy's verdict is
scored with and without the app's 5 mm rule (rain on the spray day itself); PRZM's verdict never has it.

An event is scored for a window length N only if (in this order; the first reason that fails is counted):
  - its run is in the prediction file (other runs are not read at all);
  - every feature row of that spraying has trusted pesticide results (`pest_clean`)       -> not_clean;
  - the run has a rain day at or after the last day of the window, so the simulation does
    not end inside it                                                                       -> simulation_ends;
  - the application years of the spray day and of the last window day are both scored
    in the prediction file                                                                  -> year_not_scored;
  - every rain-day row of the window in the feature table has a prediction                -> rows_missing;
  - the spray day lies in a spray season the models know (`appdata.in_spray_season`)       -> outside_season.
Days with less than 1 mm of rain are not in the feature table. The copy predicts nothing for them, and
PRZM's loss on them is left out here too; `dry_day_loss` checks in the daily files how much that is.

Scores, for each 5 mm rule (with/without), N, limit, group (all, spray season, year) and method:
the 3x3 table copy x PRZM, `said_ok`, `said_avoid`, `dangerous` (said OK, PRZM Avoid) and its share of the
OK answers, `costly` (said Avoid, PRZM's worst day under half the limit, i.e. PRZM says OK) and its share of
the Avoid answers, and the share of PRZM's Avoid events that were missed (said OK).

Methods besides the copy, on the same events:
  rain_total_fitted  "Avoid if more than X mm fall in the window". X is chosen leaving one year out: for each
                     year, the largest X on a 0-150 mm grid whose dangerous share on the OTHER years is not
                     above the copy's dangerous share on those years. With one year only, X is fitted on it.
  rain_day_20mm      "Avoid if any day of the window has 20 mm or more" (the project's rule of thumb).
  rain_pat_2mm       "Avoid if any day from 2 days before to 2 days after the spray day has more than 2 mm" (the first
                     rule of the FOCUS Pesticide Application Tool, FOCUS SWS final report, section 5.6.4: "No more
                     than 2 mm/day of precipitation should occur on any day within two days before or after an
                     application"). FOCUS uses it to pick worst-case-timed but plausible spray dates in its
                     scenarios, not as advice; it is scored here only as a reference rule. Its second rule (at
                     least 10 mm within 10 days after) is not used. The feature table has every day with 1 mm or
                     more, so a day not in it had less than 1 mm and passes. The two days before come from a
                     second read of the feature table (`rain_before_spraying`); a day before the first row of a
                     run (first three days, warm-up period) counts as dry, and such events are counted.
  always_ok          always OK (with the 5 mm rule: OK unless it rains 5 mm on the spray day).
A rain rule is "nearly as good" when its dangerous share is at most 1 point above the copy's and it says
OK on at most 5 points fewer of the events.

Result files (in the data set's results folder): spray_verdict_check.json and spray_verdict_check.csv.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import appdata as ad
from .features import DEFAULT_RATE_KGHA, MIN_RAIN_MM
from .models import DEFAULT_SHARE_OF_DOSE_PCT, SHARE_OF_DOSE_LIMITS_PCT, is_high_loss, spray_window
from .quality import app_year
from .whatif import window_length

HORIZONS = (3, 5, 7)                 # the app's slider: days after the spray day, from 3 to 7
VERDICTS = ("OK", "Caution", "Avoid")
METHODS = ("copy", "rain_total_fitted", "rain_day_20mm", "rain_pat_2mm", "always_ok")
RAIN_METHODS = ("rain_total_fitted", "rain_day_20mm", "rain_pat_2mm")
RAIN_DAY_RULE_MM = 20.0              # the project's rule of thumb: a day with 20 mm or more
PAT_RAIN_MM = 2.0                    # FOCUS PAT: no more than 2 mm/day ...
PAT_DAYS = 2                         # ... on any day within two days before or after the application
RAIN_GRID_MM = np.arange(0, 151, 1.0)
NEARLY_DANGER = 0.01                 # "nearly as good": dangerous share at most 1 point above the copy's ...
NEARLY_OK = 0.05                     # ... and OK on at most 5 points fewer of the events
REASONS = ("not_clean", "simulation_ends", "year_not_scored", "rows_missing", "outside_season")
OUT_JSON = "spray_verdict_check.json"
OUT_CSV = "spray_verdict_check.csv"
FEATURE_COLUMNS = ["run", "date", "days_since_app", "pest_clean", "rain_mm", "app_rate_kgha"]
PREDICTION_COLUMNS = ["year", "date", "run", "loss_gha", "loss_pred"]
BATCH_ROWS = 1_000_000
HEADLINE = (7, DEFAULT_SHARE_OF_DOSE_PCT)      # what the command line prints: N = 7, 0.1 % of the dose
FILE_KINDS = {
    "held_out_years": "held-out-year predictions of `train --cv`: every year is scored by models trained without "
                      "it. This is the headline result.",
    "new_runs": "predictions of the frozen models on the runs of a test-only data set (`check`). Their fields "
                "and years were in the training data, so this result is optimistic.",
}
LIMITS_OF_THIS_CHECK = [
    "The weather is the weather that really fell. Errors of the weather forecast are not part of this check.",
    "The spray dates are those of the simulations, not days a farmer chose.",
    "The fields are the simulated fields of the training runs (real field soils, but only these).",
    "The truth is the simulator PRZM, not measurements on fields.",
    "Days with less than 1 mm of rain are left out (see dry_day_loss).",
]


# --------------------------------------------------------------------------- #
# 1. Sprayings and their windows, from the feature table
# --------------------------------------------------------------------------- #
def season_table(features_path, runs, max_days: int, batch_rows: int = BATCH_ROWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every spraying of the given runs, and the feature rows of its first `max_days` + 1 days.

    The feature table is read in batches with only the columns needed, and only rows of `runs` are kept
    (the varied table has 22.6 million rows).
    Returns (seasons, window_rows):
      seasons: run, spray_date, clean (all its rows trusted), last_day (highest days_since_app, i.e. how far
               the run reaches after this spraying), dose (kg/ha). `.attrs["feature_rows_read"]`.
      window_rows: run, date, spray_date, dsa (days since spraying), rain_mm, for dsa <= max_days.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(features_path)
    have = set(pf.schema_arrow.names)
    missing = {"run", "date", "days_since_app", "pest_clean", "rain_mm"} - have
    if missing:
        raise ValueError(f"{features_path} has no column(s) {sorted(missing)}: is it a feature table?")
    cols = [c for c in FEATURE_COLUMNS if c in have]
    runs = {str(r) for r in runs}
    seasons, windows, read = [], [], 0
    for b in pf.iter_batches(batch_size=batch_rows, columns=cols):
        d = b.to_pandas()
        read += len(d)
        d = d[d["days_since_app"].notna() & d["run"].isin(runs)]
        if not len(d):
            continue
        d = d.assign(run=d["run"].astype(str), dsa=d["days_since_app"].round().astype(int))
        d["spray_date"] = d["date"] - pd.to_timedelta(d["dsa"], unit="D")
        d["dose"] = (d["app_rate_kgha"].astype(float).round(4) if "app_rate_kgha" in d.columns
                     else DEFAULT_RATE_KGHA)
        seasons.append(d.groupby(["run", "spray_date"]).agg(
            clean=("pest_clean", "all"), last_day=("dsa", "max"), dose=("dose", "first")))
        windows.append(d.loc[d["dsa"] <= max_days, ["run", "date", "spray_date", "dsa", "rain_mm"]])
    if seasons:      # a spraying can be split over two batches
        s = pd.concat(seasons).groupby(level=[0, 1]).agg(clean=("clean", "all"), last_day=("last_day", "max"),
                                                          dose=("dose", "first")).reset_index()
        w = pd.concat(windows, ignore_index=True)
    else:
        s = pd.DataFrame({"run": pd.Series(dtype=str), "spray_date": pd.Series(dtype="datetime64[ns]"),
                          "clean": pd.Series(dtype=bool), "last_day": pd.Series(dtype=int),
                          "dose": pd.Series(dtype=float)})
        w = pd.DataFrame({"run": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "spray_date": pd.Series(dtype="datetime64[ns]"), "dsa": pd.Series(dtype=int),
                          "rain_mm": pd.Series(dtype=float)})
    s.attrs["feature_rows_read"] = read
    before, first_day = rain_before_spraying(features_path, s, PAT_DAYS, batch_rows)
    s["rain_before_max_mm"] = before
    s["days_before_in_table"] = (pd.DatetimeIndex(s["spray_date"]) - pd.Timedelta(days=PAT_DAYS)
                                 >= pd.DatetimeIndex(s["run"].map(first_day))) if len(s) else np.array([], bool)
    return s, w


def rain_before_spraying(features_path, seasons: pd.DataFrame, days: int = PAT_DAYS,
                         batch_rows: int = BATCH_ROWS) -> tuple[np.ndarray, pd.Series]:
    """Most rain on one of the `days` days before each spraying (0 where none of them is a rain day), in the
    order of `seasons`, and the first date of each run in the feature table.

    A second read of the feature table with three columns: the rows before a spraying belong to the
    previous spraying (or to none), so `season_table` does not keep them.
    """
    import pyarrow.parquet as pq

    out = np.zeros(len(seasons))
    first_day = pd.Series(dtype="datetime64[ns]")
    if not len(seasons):
        return out, first_day
    want = pd.concat([pd.DataFrame({"run": seasons["run"].astype(str).to_numpy(),
                                    "date": pd.DatetimeIndex(seasons["spray_date"]) - pd.Timedelta(days=k),
                                    "i": np.arange(len(seasons))}) for k in range(1, days + 1)], ignore_index=True)
    runs = set(want["run"])
    firsts = []
    for b in pq.ParquetFile(features_path).iter_batches(batch_size=batch_rows, columns=["run", "date", "rain_mm"]):
        d = b.to_pandas()
        d = d[d["run"].astype(str).isin(runs)].assign(run=lambda x: x["run"].astype(str))
        if not len(d):
            continue
        firsts.append(d.groupby("run")["date"].min())
        hit = want.merge(d, on=["run", "date"])
        if len(hit):
            np.maximum.at(out, hit["i"].to_numpy(), hit["rain_mm"].to_numpy(dtype=float))
    if firsts:
        first_day = pd.concat(firsts).groupby(level=0).min()
    return out, first_day


def event_table(predictions: pd.DataFrame, seasons: pd.DataFrame, window_rows: pd.DataFrame, meta: dict | None = None,
                horizons=HORIZONS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One row per spray event of a run in `predictions`, with what decides whether it is scored.

    Returns (events, rows, counts):
      events: event (id), run, spray_date, dose, year (application year), season, in_season,
              rain_spray_day_mm, rain_pat_max_mm (most rain on a day from PAT_DAYS before to PAT_DAYS after
              the spray day), and for every N: rows_features_N, rows_scored_N, rain_sum_N, rain_max_N,
              excluded_N (the first reason that fails, "" if scored) and usable_N.
      rows:   the window rows with event, dsa, rain_mm, loss_gha (PRZM) and loss_pred (copy).
      counts: how many events were found and why each was left out, per N.
    """
    p = predictions[["run", "date", "loss_gha", "loss_pred"]].copy()
    p["run"] = p["run"].astype(str)
    runs = set(p["run"].unique())
    years = {int(y) for y in pd.unique(predictions["year"])}
    ev = seasons[seasons["run"].isin(runs)].sort_values(["run", "spray_date"]).reset_index(drop=True)
    ev["event"] = np.arange(len(ev))
    ev["year"] = app_year(pd.DatetimeIndex(ev["spray_date"])) if len(ev) else np.array([], dtype=int)
    ev["season"] = spray_window(pd.DatetimeIndex(ev["spray_date"]).dayofyear)
    ev["in_season"] = ad.in_spray_season(ev["spray_date"], meta) if len(ev) else np.array([], dtype=bool)
    rows = window_rows.merge(ev[["run", "spray_date", "event"]], on=["run", "spray_date"])
    rows = rows.merge(p, on=["run", "date"], how="left")
    rows["scored"] = rows["loss_gha"].notna() & rows["loss_pred"].notna()
    rows = rows.drop(columns=["run", "spray_date"])
    by_event = lambda s, fill=0.0: s.reindex(ev["event"]).fillna(fill).to_numpy()  # noqa: E731
    ev["rain_spray_day_mm"] = by_event(rows[rows["dsa"] == 0].groupby("event")["rain_mm"].max())
    before = ev["rain_before_max_mm"].to_numpy(dtype=float) if "rain_before_max_mm" in ev else np.zeros(len(ev))
    ev["rain_pat_max_mm"] = np.fmax(before, by_event(rows[rows["dsa"] <= PAT_DAYS].groupby("event")["rain_mm"].max()))
    counts = {"sprayings_of_scored_runs": int(len(ev)), "prediction_rows": int(len(predictions)),
              "years_scored": sorted(years), "by_horizon": {}}
    for n in horizons:
        last = window_length(n) - 1
        w = rows[rows["dsa"] <= last]
        g = w.groupby("event")
        ev[f"rows_features_{n}"] = by_event(g.size()).astype(int)
        ev[f"rows_scored_{n}"] = by_event(g["scored"].sum()).astype(int)
        ev[f"rain_sum_{n}"] = by_event(g["rain_mm"].sum())
        ev[f"rain_max_{n}"] = by_event(g["rain_mm"].max())
        end = pd.DatetimeIndex(ev["spray_date"]) + pd.Timedelta(days=last)
        fails = {
            "not_clean": ~ev["clean"].to_numpy(dtype=bool),
            "simulation_ends": ev["last_day"].to_numpy() < last,
            "year_not_scored": ~(ev["year"].isin(years).to_numpy()
                                 & pd.Series(app_year(end) if len(ev) else [], dtype=float).isin(years).to_numpy()),
            "rows_missing": ev[f"rows_features_{n}"].to_numpy() != ev[f"rows_scored_{n}"].to_numpy(),
            "outside_season": ~ev["in_season"].to_numpy(dtype=bool),
        }
        reason = np.full(len(ev), "", dtype=object)
        for name in reversed(REASONS):             # the first reason in REASONS that fails wins
            reason[fails[name]] = name
        ev[f"excluded_{n}"] = reason
        ev[f"usable_{n}"] = reason == ""
        crosses = (app_year(end) != ev["year"].to_numpy()) if len(ev) else np.array([], dtype=bool)
        counts["by_horizon"][str(n)] = {
            "scored": int(ev[f"usable_{n}"].sum()),
            **{f"left_out_{r}": int((reason == r).sum()) for r in REASONS},
            "scored_window_crosses_1_march": int((crosses & ev[f"usable_{n}"].to_numpy()).sum()),
        }
    return ev, rows, counts


# --------------------------------------------------------------------------- #
# 2. Verdicts: the app's own function
# --------------------------------------------------------------------------- #
def app_verdicts(events: pd.DataFrame, rows: pd.DataFrame, horizon_days: int, limit_pct: float, loss_col: str,
                 rain_rule: bool) -> np.ndarray:
    """The app's status for each event (in the order of `events`), from the daily losses in `rows[loss_col]`.

    events: event, dose (kg/ha), rain_spray_day_mm. rows: event, dsa, loss_col (days not in `rows` lose nothing).
    As in the app: high-loss days are counted on the unrounded daily values (`is_high_loss`), the worst day
    is rounded to 0.001 g/ha, and `appdata.day_statuses` decides, once per dose. `rain_rule`: also apply the
    app's rule that a spray day with RAIN_DAY_MM or more of rain is never OK.
    """
    w = rows[rows["dsa"] < window_length(horizon_days)]
    dose_of = pd.Series(events["dose"].to_numpy(dtype=float), index=events["event"].to_numpy())
    w = w[w["event"].isin(dose_of.index)]
    high = pd.Series(is_high_loss(w[loss_col].to_numpy(dtype=float), dose_of.reindex(w["event"]).to_numpy(), limit_pct),
                     index=w.index).groupby(w["event"]).sum()
    worst = w.groupby("event")[loss_col].max()
    n_high = high.reindex(events["event"]).fillna(0).astype(int).to_numpy()
    worst = [round(float(x), 3) for x in worst.reindex(events["event"]).fillna(0.0)]
    out = np.empty(len(events), dtype=object)
    for dose, idx in events.groupby("dose").indices.items():
        table = pd.DataFrame({"rank": 1,                      # the window is complete: never "No forecast"
                              "high_loss_days": n_high[idx], "worst_day_loss_gha": [worst[i] for i in idx]})
        rain = events["rain_spray_day_mm"].to_numpy()[idx].tolist() if rain_rule else None
        out[idx] = ad.day_statuses(table, ad.limit_gha(limit_pct, dose), None, rain)
    return out


# --------------------------------------------------------------------------- #
# 3. Scores and the rain-only rules
# --------------------------------------------------------------------------- #
def verdict_scores(said, przm) -> dict:
    """The 3x3 table (`<said>_vs_przm_<PRZM>`) and the counts and shares that matter for a farmer."""
    said, przm = np.asarray(said, dtype=object), np.asarray(przm, dtype=object)
    cells = {f"{p}_vs_przm_{t}": int(((said == p) & (przm == t)).sum()) for p in VERDICTS for t in VERDICTS}
    n = len(said)
    n_ok, n_avoid = int((said == "OK").sum()), int((said == "Avoid").sum())
    dangerous = cells["OK_vs_przm_Avoid"]
    costly = cells["Avoid_vs_przm_OK"]
    przm_avoid = int((przm == "Avoid").sum())
    share = lambda a, b: a / b if b else None  # noqa: E731
    return {"events": n, **cells, "said_ok": n_ok, "ok_share": share(n_ok, n), "said_avoid": n_avoid,
            "dangerous": dangerous, "dangerous_share_of_ok": share(dangerous, n_ok),
            "costly": costly, "costly_share_of_avoid": share(costly, n_avoid),
            "przm_avoid": przm_avoid, "przm_avoid_missed_share": share(dangerous, przm_avoid)}


def _fit_rain_total(rain, wet, przm, copy, grid) -> float | None:
    """Largest X in `grid` whose dangerous share is not above the copy's (None: not even the smallest)."""
    said_ok = copy == "OK"
    target = float((said_ok & (przm == "Avoid")).sum() / said_ok.sum()) if said_ok.any() else 0.0
    dry = ~wet
    all_ok = np.sort(rain[dry])
    bad_ok = np.sort(rain[dry & (przm == "Avoid")])
    n_ok = np.searchsorted(all_ok, grid, side="right")            # said OK at X: rain <= X and no rain on the day
    n_bad = np.searchsorted(bad_ok, grid, side="right")
    share = np.divide(n_bad, n_ok, out=np.zeros(len(grid)), where=n_ok > 0)
    good = np.flatnonzero(share <= target + 1e-12)
    return float(grid[good[-1]]) if len(good) else None


def rain_total_rule(rain_mm, years, przm, copy, wet=None, grid=RAIN_GRID_MM) -> tuple[np.ndarray, dict, bool]:
    """'Avoid if more than X mm fall in the window', X chosen leaving one year out (see the module text).

    rain_mm: rain in the window of each event; years: its application year; przm, copy: verdicts;
    wet: True where the 5 mm rule makes the day Avoid anyway (None: no such rule).
    Returns (verdicts, {year: X}, fitted_in_sample). X is None when not even 0 mm is safe enough; then the
    rule says Avoid for every event of that year. With one year only, X is fitted on that year itself.
    """
    rain, years = np.asarray(rain_mm, dtype=float), np.asarray(years)
    przm, copy = np.asarray(przm, dtype=object), np.asarray(copy, dtype=object)
    wet = np.zeros(len(rain), bool) if wet is None else np.asarray(wet, dtype=bool)
    out, chosen = np.empty(len(rain), dtype=object), {}
    distinct = np.unique(years)
    in_sample = len(distinct) == 1
    for y in distinct:
        test = years == y
        fit = test if in_sample else ~test
        x = _fit_rain_total(rain[fit], wet[fit], przm[fit], copy[fit], np.asarray(grid, dtype=float))
        chosen[str(int(y))] = x
        ok = (rain[test] <= x) & ~wet[test] if x is not None else np.zeros(int(test.sum()), bool)
        out[test] = np.where(ok, "OK", "Avoid")
    return out, chosen, in_sample


def _rain_day_rule(rain_max, wet) -> np.ndarray:
    return np.where((np.asarray(rain_max) >= RAIN_DAY_RULE_MM) | wet, "Avoid", "OK").astype(object)


def _pat_rule(rain_pat_max, wet) -> np.ndarray:
    """FOCUS PAT window: Avoid if a day from 2 days before to 2 days after the spray day has more than 2 mm."""
    return np.where((np.asarray(rain_pat_max, dtype=float) > PAT_RAIN_MM) | wet, "Avoid", "OK").astype(object)


def _always_ok(wet) -> np.ndarray:
    return np.where(wet, "Avoid", "OK").astype(object)


def _range(values) -> list | None:
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return [float(min(v)), float(max(v))] if v else None


def nearly_as_good(rule: dict, copy: dict) -> tuple[bool, bool]:
    """(nearly as good, as good or better) for the scores of a rain rule and of the copy on the same events."""
    d_rule, d_copy = rule["dangerous_share_of_ok"] or 0.0, copy["dangerous_share_of_ok"] or 0.0
    ok_rule, ok_copy = rule["ok_share"] or 0.0, copy["ok_share"] or 0.0
    near = d_rule <= d_copy + NEARLY_DANGER + 1e-12 and ok_rule >= ok_copy - NEARLY_OK - 1e-12
    better = d_rule <= d_copy + 1e-12 and ok_rule >= ok_copy - 1e-12
    return bool(near), bool(better)


def check_spray_verdicts(predictions: pd.DataFrame, seasons: pd.DataFrame, window_rows: pd.DataFrame,
                         meta: dict | None = None, horizons=HORIZONS,
                         limits_pct=SHARE_OF_DOSE_LIMITS_PCT) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """The whole check without reading or writing files. Returns (summary, table, events).

    predictions: year, date, run, loss_gha (PRZM), loss_pred (copy); seasons and window_rows from `season_table`;
    meta: the models' meta.json (for the spray season; None: February to April, as for models that know 1 March).
    table: one row per 5 mm rule, N, limit, group and method (the CSV file).
    """
    ev, rows, counts = event_table(predictions, seasons, window_rows, meta, horizons)
    table, headline = [], []
    for n in horizons:
        e = ev[ev[f"usable_{n}"]].reset_index(drop=True)
        years = e["year"].to_numpy()
        groups = [("all", "all", np.ones(len(e), bool))]
        groups += [("season", s, (e["season"] == s).to_numpy()) for s in sorted(e["season"].unique())]
        groups += [("year", str(y), years == y) for y in sorted(np.unique(years))]
        for pct in limits_pct:
            przm = app_verdicts(e, rows, n, pct, "loss_gha", rain_rule=False)       # PRZM: loss only
            for rule in (False, True):
                wet = (e["rain_spray_day_mm"].to_numpy() >= ad.RAIN_DAY_MM) if rule else np.zeros(len(e), bool)
                copy = app_verdicts(e, rows, n, pct, "loss_pred", rain_rule=rule)
                fitted, xs, in_sample = rain_total_rule(e[f"rain_sum_{n}"], years, przm, copy, wet)
                said = {"copy": copy, "rain_total_fitted": fitted,
                        "rain_day_20mm": _rain_day_rule(e[f"rain_max_{n}"], wet),
                        "rain_pat_2mm": _pat_rule(e["rain_pat_max_mm"], wet), "always_ok": _always_ok(wet)}
                key = {"rule_5mm": "with" if rule else "without", "horizon_days": n, "limit_pct": float(pct)}
                scores = {}
                for kind, name, m in groups:
                    for method, v in said.items():
                        s = verdict_scores(v[m], przm[m])
                        table.append({**key, "group_kind": kind, "group": name, "method": method, **s})
                        if kind == "all":
                            scores[method] = dict(s)
                        elif kind == "year":
                            scores[method].setdefault("_years", []).append(s)
                for method, s in scores.items():
                    by_year = s.pop("_years", [])
                    s["dangerous_share_of_ok_range_over_years"] = _range(x["dangerous_share_of_ok"] for x in by_year)
                    s["ok_share_range_over_years"] = _range(x["ok_share"] for x in by_year)
                    s["costly_share_of_avoid_range_over_years"] = _range(x["costly_share_of_avoid"] for x in by_year)
                near = {m: nearly_as_good(scores[m], scores["copy"]) for m in RAIN_METHODS}
                headline.append({
                    **key, "events": int(len(e)),
                    "copy_vs_przm": {f"copy {p}": {f"PRZM {t}": scores["copy"][f"{p}_vs_przm_{t}"] for t in VERDICTS}
                                     for p in VERDICTS},
                    "methods": scores,
                    "rain_total_threshold_mm_by_held_out_year": xs, "rain_total_fitted_in_sample": in_sample,
                    "rain_rules_nearly_as_good": [m for m in RAIN_METHODS if near[m][0]],
                    "rain_rules_as_good_or_better": [m for m in RAIN_METHODS if near[m][1]],
                    "rain_rule_nearly_as_good": any(v[0] for v in near.values()),
                })
    if "days_before_in_table" in ev:
        counts["pat_rule_days_before_not_in_feature_table"] = int((~ev["days_before_in_table"].astype(bool)).sum())
    summary = {
        "window": "the spray day and the N days after it (N + 1 days), as in the app",
        "pat_rule": ("rain_pat_2mm: Avoid if any day from 2 days before to 2 days after the spray day has more than "
                     "2 mm (FOCUS PAT, FOCUS SWS final report 5.6.4; a scenario rule for worst-case spray timing, "
                     "scored here as a reference only, not the app's rule)"),
        "horizons_days": [int(n) for n in horizons], "limits_pct": [float(p) for p in limits_pct],
        "events": counts, "headline": headline, "limits_of_this_check": LIMITS_OF_THIS_CHECK,
    }
    return summary, pd.DataFrame(table), ev


def headline_entry(summary: dict, horizon_days: int = HEADLINE[0], limit_pct: float = HEADLINE[1],
                   rule_5mm: str = "with") -> dict | None:
    """One entry of `summary["headline"]` (None if it is not there)."""
    for h in summary.get("headline") or []:
        if (h.get("horizon_days") == horizon_days and abs(float(h.get("limit_pct", -1)) - float(limit_pct)) < 1e-12
                and h.get("rule_5mm") == rule_5mm):
            return h
    return None


# --------------------------------------------------------------------------- #
# 4. Dry days: PRZM loss on days the feature table leaves out
# --------------------------------------------------------------------------- #
def dry_day_loss(events: pd.DataFrame, interim, horizon_days: int = HEADLINE[0],
                 limit_pct: float = HEADLINE[1]) -> dict:
    """How much PRZM loss falls on days with less than 1 mm of rain inside the scored windows?

    Those days are not in the feature table, so neither the copy nor PRZM's verdict above sees them (snow
    melt can give runoff on a dry day). Read from the daily files `<interim>/daily/<run>.parquet` (the
    output of `qc`); without them: {"checked": False, ...}. PRZM's verdict is worked out twice with
    `app_verdicts`: from the rain days only (as in the check) and from all days.
    """
    folders = [Path(f) / "daily" for f in ([interim] if isinstance(interim, (str, Path)) else (interim or []))]
    folders = [f for f in folders if f.is_dir()]
    if not folders:
        return {"checked": False, "note": "not checked: no daily files of the runs (folder <interim>/daily) were found"}
    e = events[events[f"usable_{horizon_days}"]]
    days = window_length(horizon_days)
    parts, no_file = [], 0
    for run, g in e.groupby("run"):
        path = next((f / f"{run}.parquet" for f in folders if (f / f"{run}.parquet").is_file()), None)
        if path is None:
            no_file += len(g)
            continue
        d = pd.read_parquet(path, columns=["rain_mm", "pest_runoff_gha"])
        start = pd.DatetimeIndex(d.index).get_indexer(pd.DatetimeIndex(g["spray_date"]))
        loss = d["pest_runoff_gha"].fillna(0.0).to_numpy(dtype=float)
        rainy = d["rain_mm"].to_numpy(dtype=float) >= MIN_RAIN_MM
        for event, i in zip(g["event"], start):
            if i < 0 or i + days > len(d):
                no_file += 1
                continue
            parts.append(pd.DataFrame({"event": event, "dsa": np.arange(days), "loss_all": loss[i:i + days],
                                       "rainy": rainy[i:i + days]}))
    if not parts:
        return {"checked": True, "horizon_days": int(horizon_days), "limit_pct": float(limit_pct), "events_checked": 0,
                "events_without_daily_file": no_file}
    rows = pd.concat(parts, ignore_index=True)
    rows["loss_rain"] = rows["loss_all"].where(rows["rainy"], 0.0)
    rows["loss_dry"] = rows["loss_all"] - rows["loss_rain"]
    done = e[e["event"].isin(rows["event"].unique())].reset_index(drop=True)
    dose = rows["event"].map(done.set_index("event")["dose"]).to_numpy(dtype=float)
    per = rows.assign(reach=is_high_loss(rows["loss_dry"].to_numpy(), dose, limit_pct) & ~rows["rainy"]).groupby("event")
    before = app_verdicts(done, rows, horizon_days, limit_pct, "loss_rain", rain_rule=False)
    after = app_verdicts(done, rows, horizon_days, limit_pct, "loss_all", rain_rule=False)
    changed = pd.Series([f"{b} -> {a}" for b, a in zip(before, after) if b != a], dtype=object).value_counts()
    total = float(rows["loss_all"].sum())
    return {"checked": True, "horizon_days": int(horizon_days), "limit_pct": float(limit_pct),
            "events_checked": int(len(done)), "events_without_daily_file": int(no_file),
            "events_with_loss_on_dry_days": int((per["loss_dry"].max() > 0).sum()),
            "loss_on_dry_days_share_of_window_loss": float(rows["loss_dry"].sum()) / total if total > 0 else None,
            "events_where_a_dry_day_reaches_the_limit": int(per["reach"].any().sum()),
            "events_whose_przm_verdict_changes_with_dry_days": int(changed.sum()),
            "przm_verdict_changes": {str(k): int(v) for k, v in changed.items()}}


# --------------------------------------------------------------------------- #
# 5. Files
# --------------------------------------------------------------------------- #
def file_kind(predictions_path) -> str:
    """'held_out_years' for the predictions of `train --cv`, else 'new_runs' (those of `check`)."""
    return "held_out_years" if Path(predictions_path).name.endswith("_cv_predictions.parquet") else "new_runs"


def rows_check(predictions_rows: int, results, kind: str) -> dict:
    """For the held-out-year file: does its row count equal `rows_scored` in cv_summary.json?"""
    if kind != "held_out_years":
        return {"applies": False, "note": "only for the held-out-year file"}
    cv = ad.read_json(Path(results) / "cv_summary.json")
    want = ad.number(ad.dig(cv, "rows_scored"))
    return {"applies": True, "prediction_rows": int(predictions_rows),
            "cv_summary_rows_scored": None if want is None else int(want),
            "equal": None if want is None else int(want) == int(predictions_rows)}


def write_spray_check(predictions_path, features_path, model_dir, results, interim=None,
                      batch_rows: int = BATCH_ROWS) -> dict:
    """Run the check on files and write spray_verdict_check.json and .csv to `results`. Returns the summary.

    model_dir: only its meta.json is read (which spray days the models know). interim: folder(s) with the
    daily files, for `dry_day_loss` (optional).
    """
    t0 = time.perf_counter()
    meta = json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8"))
    P = pd.read_parquet(predictions_path, columns=PREDICTION_COLUMNS)
    runs = pd.unique(P["run"].astype(str))
    seasons, windows = season_table(features_path, runs, window_length(max(HORIZONS)) - 1, batch_rows)
    summary, table, ev = check_spray_verdicts(P, seasons, windows, meta)
    kind = file_kind(predictions_path)
    summary = {
        "predictions": Path(predictions_path).as_posix(), "file_kind": kind, "what_the_file_is": FILE_KINDS[kind],
        "features": Path(features_path).as_posix(), "models_meta": (Path(model_dir) / "meta.json").as_posix(),
        "feature_rows_read": int(seasons.attrs.get("feature_rows_read", 0)),
        "rows_check": rows_check(len(P), results, kind),
        **summary,
    }
    del P, windows
    summary["dry_day_loss"] = dry_day_loss(ev, interim)
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / OUT_CSV, index=False)
    (results / OUT_JSON).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summary_lines(summary: dict, horizon_days: int = HEADLINE[0], limit_pct: float = HEADLINE[1]) -> list[str]:
    """A short printed summary: N = 7 days, 0.1 % of the dose, with and without the 5 mm rule."""
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f} %"  # noqa: E731
    by_n = (summary.get("events") or {}).get("by_horizon", {}).get(str(horizon_days), {})
    lines = [f"file: {summary.get('predictions', '')} ({summary.get('file_kind', '')})",
             f"sprayings of the scored runs: {summary['events']['sprayings_of_scored_runs']:,} | scored with "
             f"N = {horizon_days}: {by_n.get('scored', 0):,} | left out: "
             + ", ".join(f"{r} {by_n.get('left_out_' + r, 0):,}" for r in REASONS),
             f"window: the spray day and the {horizon_days} days after it; high-loss day: "
             f"{limit_pct:g} % of the dose; truth: PRZM's verdict from its loss (never the 5 mm rule)", ""]
    lines.append(f"{'5 mm rule':10s}{'method':20s}{'said OK':>9s}{'dangerous':>11s}{'of OK':>8s}"
                 f"{'said Avoid':>12s}{'costly':>8s}{'of Avoid':>10s}{'missed':>8s}")
    for rule in ("without", "with"):
        h = headline_entry(summary, horizon_days, limit_pct, rule)
        if h is None:
            continue
        for m in METHODS:
            s = h["methods"][m]
            lines.append(f"{rule:10s}{m:20s}{s['said_ok']:>9,}{s['dangerous']:>11,}{pct(s['dangerous_share_of_ok']):>8s}"
                         f"{s['said_avoid']:>12,}{s['costly']:>8,}{pct(s['costly_share_of_avoid']):>10s}"
                         f"{pct(s['przm_avoid_missed_share']):>8s}")
    h = headline_entry(summary, horizon_days, limit_pct, "with")
    if h is not None:
        lines += ["", "copy (rows) against PRZM (columns), with the 5 mm rule:",
                  pd.DataFrame(h["copy_vs_przm"]).T.to_string()]
        r = h["methods"]["copy"]["dangerous_share_of_ok_range_over_years"]
        if r:
            lines.append(f"dangerous share of OK, range over the years: {pct(r[0])} to {pct(r[1])}")
        better = h["rain_rules_as_good_or_better"]
        if better:
            lines.append(f"A RAIN-ONLY RULE IS AS GOOD AS THE COPY OR BETTER here: {', '.join(better)}.")
        elif h["rain_rule_nearly_as_good"]:
            lines.append(f"A RAIN-ONLY RULE IS NEARLY AS GOOD AS THE COPY here: {', '.join(h['rain_rules_nearly_as_good'])} "
                         f"(dangerous share at most {100 * NEARLY_DANGER:g} point above, OK on at most "
                         f"{100 * NEARLY_OK:g} points fewer sprayings).")
        else:
            lines.append("No rain-only rule is nearly as good as the copy here.")
    rc = summary.get("rows_check") or {}
    if rc.get("applies"):
        lines.append(f"prediction rows {rc['prediction_rows']:,}; rows_scored in cv_summary.json: "
                     f"{'not found' if rc['cv_summary_rows_scored'] is None else format(rc['cv_summary_rows_scored'], ',')}"
                     + ("" if rc["equal"] is None else (" (equal)" if rc["equal"] else " (NOT EQUAL)")))
    dd = summary.get("dry_day_loss") or {}
    if dd.get("checked"):
        lines.append(f"dry days: {dd.get('events_with_loss_on_dry_days', 0):,} of {dd.get('events_checked', 0):,} sprayings "
                     f"lose pesticide on a day with less than 1 mm of rain; PRZM's verdict changes for "
                     f"{dd.get('events_whose_przm_verdict_changes_with_dry_days', 0):,} of them "
                     f"({dd.get('events_without_daily_file', 0):,} without a daily file).")
    else:
        lines.append("dry days: not checked (no daily files found).")
    return lines
