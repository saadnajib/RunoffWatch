"""
A test only: is a hurdle (two-part) model better for the RUNOFF WATER than the current runoff model?

Most rain days give no runoff in PRZM, but a single tweedie model predicts a little runoff on
many of them. A hurdle model splits the question in two:

    classifier   is there runoff today (runoff > threshold_mm)?          -> p
    regressor    how many mm, on the days that have runoff?               -> mu
    prediction   p x mu (the expected value); the "hard" version is mu if p >= 0.5, else 0

Both sides are trained in every fold of the leave-one-year-out test of `models.yearly_cv`
(the same folds, rows, features, early stopping and validation rows), so the only difference
is the model. Nothing is saved under models/; the frozen models stay as they are, whatever
the result. Output: `hurdle_check.json` and `hurdle_check_by_year.csv` in the results folder.

Threshold: PRZM writes runoff with four significant digits, so tiny amounts (0.001 mm) are
possible; 0.01 mm is far below anything that carries pesticide that matters, and is the same
as the smallest cut-off asked about on dry days. Regressor objective: tweedie with the same
power (1.2) as the current runoff model, so the two sides differ only in being one or two
parts. Gamma was not taken: it counts relative errors, so it gives small runoff days the same
weight as storms, while the headline score (R2 in mm) is decided by the storms.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .features import RUNOFF_FEATURES
from .models import RUNOFF_PARAMS, _fit, _leaf, _regression_scores, cv_folds, cv_keys, cv_years, fit_runoff

THRESHOLD_MM = 0.01           # a day "has runoff" above this
DRY_CUTOFFS_MM = (0.01, 0.1)  # on days without runoff: how often is more than this predicted?
CLF_PARAMS = {"objective": "binary", "metric": "binary_logloss"}
REG_PARAMS = dict(RUNOFF_PARAMS)        # tweedie 1.2, as the current runoff model, but on runoff days only
MIN_GAIN_R2 = 0.002           # verdict: pooled daily R2 must rise by at least this ...
MAX_WORSE_YEARS = 2           # ... and the hurdle may be worse in at most this many years
MODELS = ("baseline", "hurdle_expected", "hurdle_hard")
OUT_JSON, OUT_CSV = "hurdle_check.json", "hurdle_check_by_year.csv"


# --------------------------------------------------------------------------- #
# Prediction and scores (small pure functions, tested by hand)
# --------------------------------------------------------------------------- #
def hurdle_predict(p, mu) -> tuple[np.ndarray, np.ndarray]:
    """(expected, hard): expected = p x mu; hard = mu where p >= 0.5, else 0."""
    p, mu = np.asarray(p, dtype=float), np.asarray(mu, dtype=float)
    return p * mu, np.where(p >= 0.5, mu, 0.0)


def runoff_scores(y, pred, runs, threshold_mm: float = THRESHOLD_MM) -> dict:
    """Scores of one prediction of daily runoff (mm) against PRZM.

    All rows: R2 daily, RMSE, R2 of run totals, total predicted / true.
    Days without runoff (PRZM <= threshold): how many, share predicted above 0.01 and 0.1 mm, mean predicted mm.
    Days with runoff (PRZM > threshold): how many, R2, median of |pred - true| / true.
    """
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    r2 = lambda a, b: float(r2_score(a, b)) if len(a) > 1 else None   # noqa: E731
    base = _regression_scores(y, pred, runs) if len(y) > 1 else {"r2_daily": None, "rmse_mm": None, "r2_run_totals": None}
    dry, wet = y <= threshold_mm, y > threshold_mm
    out = {"r2_daily": base["r2_daily"], "rmse_mm": base["rmse_mm"], "r2_run_totals": base["r2_run_totals"],
           "total_pred_over_true": float(pred.sum() / y.sum()) if y.sum() > 0 else None,
           "dry_days": int(dry.sum())}
    for c in DRY_CUTOFFS_MM:
        out[f"dry_share_pred_above_{c:g}mm"] = float((pred[dry] > c).mean()) if dry.any() else None
    out["dry_mean_pred_mm"] = float(pred[dry].mean()) if dry.any() else None
    out["wet_days"] = int(wet.sum())
    out["wet_r2"] = r2(y[wet], pred[wet])
    out["wet_median_rel_error"] = float(np.median(np.abs(pred[wet] - y[wet]) / y[wet])) if wet.any() else None
    return out


def verdict(pooled_r2: dict, r2_by_year: dict) -> dict:
    """'hurdle better' only if the pooled daily R2 rises by >= MIN_GAIN_R2 AND the hurdle (expected value)
    is worse than the baseline in at most MAX_WORSE_YEARS years; otherwise 'no clear gain'.

    pooled_r2: {"baseline": r2, "hurdle_expected": r2}; r2_by_year: {year: {"baseline": r2, "hurdle_expected": r2}}.
    """
    gain = pooled_r2["hurdle_expected"] - pooled_r2["baseline"]
    worse = sorted(int(y) for y, v in r2_by_year.items() if v["hurdle_expected"] < v["baseline"])
    better = gain >= MIN_GAIN_R2 and len(worse) <= MAX_WORSE_YEARS
    return {"verdict": "hurdle better" if better else "no clear gain",
            "pooled_r2_gain": float(gain), "years_worse": worse, "years_compared": len(r2_by_year),
            "rule": f"hurdle better only if the pooled daily R2 of the expected value (p x mu) rises by at least "
                    f"{MIN_GAIN_R2} AND it is worse than the current model in at most {MAX_WORSE_YEARS} of the years"}


def _sample_mask(names: pd.Series, share: float) -> np.ndarray:
    """Keep about `share` of the fields (all rows of a kept field), chosen by a hash of the name: always the same."""
    pick = {n: int(hashlib.md5(str(n).encode()).hexdigest()[:8], 16) / 16**8 < share for n in pd.unique(names)}
    return names.map(pick).to_numpy(dtype=bool)


# --------------------------------------------------------------------------- #
# Reading only what is needed
# --------------------------------------------------------------------------- #
def read_runoff_rows(features_path: str | Path, sample: float | None = None, batch_rows: int = 1_000_000):
    """Read the columns the runoff models need, in batches, keeping only rows any fold uses.

    A row is used if it is a water row (one run per field: training and stopping rows) or lies on a
    test weather file (held-out rows). Returns (table, files, year, held_out_years). The held-out
    years are counted on ALL rows (as in `yearly_cv`), before rows are dropped or sampled.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(features_path)
    have = set(pf.schema_arrow.names)
    cols = [c for c in dict.fromkeys(RUNOFF_FEATURES + ["runoff_mm", "run", "date", "met_hash", "pest_clean",
                                                       "water_row", "field"]) if c in have]
    missing = [c for c in RUNOFF_FEATURES + ["runoff_mm", "run", "date", "met_hash", "pest_clean"] if c not in have]
    if missing:
        raise ValueError(f"{features_path} lacks the columns {missing}; build it again with `features`")
    kept, files_parts, year_parts, clean_years = [], [], [], []
    for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
        b = batch.to_pandas()
        files, year = cv_keys(b["met_hash"].astype(str), b["date"])
        clean_years.append(year[b["pest_clean"].to_numpy(dtype=bool)].astype(np.int16))
        water = b["water_row"].to_numpy(dtype=bool) if "water_row" in b.columns else np.ones(len(b), dtype=bool)
        keep = water | (files == "test")
        if sample is not None and sample < 1:
            keep &= _sample_mask(b["field"] if "field" in b.columns else b["run"], sample)
        kept.append(batch.filter(pa.array(keep)))
        files_parts.append(files[keep]); year_parts.append(year[keep])
        del b, batch
    clean_years = np.concatenate(clean_years) if clean_years else np.array([], dtype=np.int16)
    years = cv_years(clean_years, np.ones(len(clean_years), dtype=bool))      # counted on all rows, as in yearly_cv
    del clean_years
    if not kept:
        raise ValueError(f"{features_path} has no rows")
    table = pa.Table.from_batches(kept).unify_dictionaries()
    del kept
    table = table.select([c for c in table.column_names if c not in ("pest_clean", "date", "met_hash")])   # in files, year
    t = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    num = [c for c in RUNOFF_FEATURES + ["runoff_mm"] if t[c].dtype != np.float32]
    if num:
        t[num] = t[num].astype("float32")
    return t, np.concatenate(files_parts), np.concatenate(year_parts), years


# --------------------------------------------------------------------------- #
# The test
# --------------------------------------------------------------------------- #
def hurdle_cv(features_path: str | Path, results_dir: str | Path, years=None, sample: float | None = None,
              threshold_mm: float = THRESHOLD_MM, rounds: int = 1500, progress=print) -> dict:
    """Current runoff model vs hurdle model, each retrained in every fold of the leave-one-year-out test.

    years: only these held-out years (a quick trial; the folds stay those of the full test).
    sample: share of the fields to use (0-1; a quick trial). Writes OUT_JSON and OUT_CSV to `results_dir`.
    """
    t0_all = time.perf_counter()
    if sample is not None and not 0 < sample <= 1:
        raise ValueError(f"--sample must lie between 0 and 1, not {sample}")
    t, files, year, all_years = read_runoff_rows(features_path, sample)
    if not all_years:
        raise ValueError(f"{features_path} has no year with trusted rows to hold out")
    chosen = all_years if not years else sorted({int(y) for y in years})
    unknown = [y for y in chosen if y not in all_years]
    if unknown:
        raise ValueError(f"years {unknown} are not held out in this test; the held-out years are {all_years}")
    water = t["water_row"].to_numpy(dtype=bool) if "water_row" in t.columns else np.ones(len(t), dtype=bool)
    y_all = t["runoff_mm"].to_numpy()
    wet = y_all > threshold_mm
    r_cols = RUNOFF_FEATURES + ["runoff_mm"]
    run = t["run"]       # a number per run (the category code) groups the run totals without millions of strings
    run_id = run.cat.codes.to_numpy() if isinstance(run.dtype, pd.CategoricalDtype) else pd.factorize(run)[0]
    progress(f"hurdle: {len(t):,} rows read ({int(water.sum()):,} water rows); held-out years {all_years}; "
             f"running {chosen}" + (f"; {100 * sample:g} % of the fields" if sample is not None and sample < 1 else ""))

    rows, pooled, minutes = [], {k: [] for k in ("year", "run", "y", *MODELS)}, {"baseline": 0.0, "hurdle": 0.0}
    folds = [f for f in cv_folds(files, year, all_years) if f[0] in chosen]
    for i, (y, is_tr, is_va, is_te) in enumerate(folds, start=1):
        progress(f"hurdle: year {y} ({i} of {len(folds)}): training on {int((is_tr & water).sum()):,} rows ...")
        tr, va = is_tr & water, is_va & water
        s = time.perf_counter()
        base = fit_runoff(t.loc[tr, r_cols], t.loc[va, r_cols], rounds)           # exactly as in _fit_models
        m_base = (time.perf_counter() - s) / 60
        s = time.perf_counter()
        n_tr = int(tr.sum())
        clf = _fit({**CLF_PARAMS, "min_data_in_leaf": _leaf(n_tr, 2000)},
                   t.loc[tr, RUNOFF_FEATURES], wet[tr].astype(int), t.loc[va, RUNOFF_FEATURES], wet[va].astype(int), rounds)
        trw, vaw = tr & wet, va & wet
        reg = _fit({**REG_PARAMS, "min_data_in_leaf": _leaf(int(trw.sum()), 2000)},
                   t.loc[trw, RUNOFF_FEATURES], y_all[trw], t.loc[vaw, RUNOFF_FEATURES], y_all[vaw], rounds)
        m_hurdle = (time.perf_counter() - s) / 60
        X = t.loc[is_te, RUNOFF_FEATURES]
        pred = {"baseline": base.predict(X)}
        p, mu = clf.predict(X), reg.predict(X)
        pred["hurdle_expected"], pred["hurdle_hard"] = hurdle_predict(p, mu)
        y_te, runs = y_all[is_te].astype(float), run_id[is_te]
        sc = {k: runoff_scores(y_te, v, runs, threshold_mm) for k, v in pred.items()}
        row = {"year": int(y), "rain_days": int(is_te.sum()), "train_minutes_baseline": round(m_base, 3),
               "train_minutes_hurdle": round(m_hurdle, 3), "trees_baseline": base.num_trees(),
               "trees_classifier": clf.num_trees(), "trees_regressor": reg.num_trees()}
        for k in MODELS:
            row.update({f"{k}__{name}": v for name, v in sc[k].items()})
        rows.append(row)
        for k, v in (("year", np.full(len(y_te), y)), ("run", runs), ("y", y_te), *pred.items()):
            pooled[k].append(v)
        minutes["baseline"] += m_base; minutes["hurdle"] += m_hurdle
        progress(f"hurdle: year {y}: daily R2 current {sc['baseline']['r2_daily']:.4f}, hurdle {sc['hurdle_expected']['r2_daily']:.4f} "
                 f"(hard {sc['hurdle_hard']['r2_daily']:.4f}); {m_base:.1f} + {m_hurdle:.1f} min")
        del base, clf, reg, X, pred, p, mu, tr, va, trw, vaw
        gc.collect()

    P = {k: np.concatenate(v) for k, v in pooled.items()}
    y_p = P["y"]           # run totals pooled: each run summed over all its held-out years
    pooled_scores = {k: runoff_scores(y_p, P[k], P["run"], threshold_mm) for k in MODELS}
    by_year = {r["year"]: {k: r[f"{k}__r2_daily"] for k in ("baseline", "hurdle_expected")} for r in rows}
    v = verdict({k: pooled_scores[k]["r2_daily"] for k in ("baseline", "hurdle_expected")}, by_year)
    trial = bool((sample is not None and sample < 1) or chosen != all_years)
    results_dir = Path(results_dir)
    headline = None
    cv_file = results_dir / "cv_summary.json"
    if cv_file.is_file():
        try:
            headline = json.loads(cv_file.read_text()).get("pooled", {}).get("runoff_r2")
        except ValueError:
            headline = None
    out = {
        "what": "Current runoff model vs a hurdle (two-part) model for the runoff water, each retrained in every fold "
                "of the leave-one-year-out test (same folds, rows, features and early stopping as `train --cv`). "
                "Nothing is saved as a model; the frozen models are not touched.",
        "verdict": v["verdict"], "verdict_detail": v,
        "trial_run": trial,
        "trial_note": ("A trial on part of the data (--years or --sample): not the answer. Run without them for the verdict."
                       if trial else None),
        "settings": {"threshold_mm": threshold_mm, "classifier": CLF_PARAMS, "regressor": REG_PARAMS,
                     "baseline": RUNOFF_PARAMS, "rounds": rounds, "early_stopping_patience": 40,
                     "prediction": "expected = p x mu; hard = mu if p >= 0.5 else 0",
                     "sample_share_of_fields": sample, "held_out_years_all": all_years, "years_run": chosen},
        "rows_scored": int(len(y_p)),
        "pooled": pooled_scores,
        "by_year": {r["year"]: {k: {name: r[f"{k}__{name}"] for name in pooled_scores[k]} for k in MODELS} for r in rows},
        "train_minutes": {k: round(v_, 2) for k, v_ in minutes.items()},
        "total_minutes": round((time.perf_counter() - t0_all) / 60, 2),
        "headline_runoff_r2_from_cv_summary": headline,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).set_index("year").round(5).to_csv(results_dir / OUT_CSV)
    (results_dir / OUT_JSON).write_text(json.dumps(out, indent=2))
    return out


def summary_lines(m: dict) -> list[str]:
    """A short table of the pooled scores and the one-line verdict, for the command line."""
    p = m["pooled"]
    show = lambda x, f="{:.4f}": "n/a" if x is None else f.format(x)   # noqa: E731
    lines = [f"{'pooled over ' + str(len(m['by_year'])) + ' years':34s}{'current':>12s}{'hurdle p*mu':>12s}{'hurdle hard':>12s}"]
    for key, name, f in (("r2_daily", "daily R2", "{:.4f}"), ("rmse_mm", "RMSE (mm)", "{:.4f}"),
                         ("r2_run_totals", "R2 of run totals", "{:.4f}"), ("total_pred_over_true", "total, pred / true", "{:.3f}"),
                         ("dry_share_pred_above_0.01mm", "no-runoff days: share > 0.01 mm", "{:.3f}"),
                         ("dry_share_pred_above_0.1mm", "no-runoff days: share > 0.1 mm", "{:.3f}"),
                         ("dry_mean_pred_mm", "no-runoff days: mean pred (mm)", "{:.4f}"),
                         ("wet_r2", "runoff days: R2", "{:.4f}"), ("wet_median_rel_error", "runoff days: median rel. error", "{:.3f}")):
        lines.append(f"{name:34s}" + "".join(f"{show(p[k][key], f):>12s}" for k in MODELS))
    lines.append(f"training minutes: current {m['train_minutes']['baseline']:.1f}, hurdle {m['train_minutes']['hurdle']:.1f}")
    v = m["verdict_detail"]
    lines.append(f"VERDICT: {m['verdict']} (pooled daily R2 {v['pooled_r2_gain']:+.4f}; hurdle worse in "
                 f"{len(v['years_worse'])} of {v['years_compared']} years)")
    if m["trial_run"]:
        lines.append("NOTE: " + m["trial_note"])
    return lines
