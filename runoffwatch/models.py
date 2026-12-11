"""
Tasks 2 and 3 - the models.

Surrogate of PRZM (Task 3), built in two physically meaningful stages:

    runoff model   daily weather + soil            -> mm of water running off        (hydrology)
    conc model     history since spraying + soil   -> g/ha of pesticide per mm runoff (chemistry)
    pesticide loss = runoff x concentration

Three sets of models are trained: one without the years 1992/1994/1996 (to test and to make
the figures), one per held-out year in `yearly_cv` (the honest score), and the final set on
all years (saved in models/ and used by the what-if tool).

The runoff model is trained on every readable run (the water side of PRZM is
sound). The conc model is trained only on rows whose pesticide results passed
the quality audit.

High-loss classifier (Task 2): is today a day with >= 1 g/ha pesticide loss?
Compared against a rain-threshold rule, logistic regression and the surrogate.

Honest evaluation: the test set holds weather files AND years that training never
saw (see `split_rows`). A split by row or by run would leak, because many runs
share one weather file and neighbouring weather files share the same storms.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import (CLASSIFIER_FEATURES, CONC_FEATURES, DEFAULT_RATE_KGHA, HIGH_LOSS_GHA, RUNOFF_FEATURES,
                       curve_number_runoff)  # noqa: F401  (re-exported)

log = logging.getLogger("runoffwatch")

CONC_OUTPUT = "g_per_ha_per_mm_per_kg_applied"   # written to meta.json; older models have "g_per_ha_per_mm"
CONC_FLOOR = 1e-7          # g/ha per mm; below this the pesticide loss is zero for all purposes
MODEL_FILES = {"runoff": "runoff.txt", "conc": "conc.txt", "high_loss": "high_loss.txt"}
SHARE_OF_DOSE_LIMITS_PCT = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)   # limits for a high-loss day, in percent of the dose
DEFAULT_SHARE_OF_DOSE_PCT = 0.1    # the limit the app starts with: one thousandth of the dose lost in one day


def is_high_loss(loss_gha, rate_kgha, pct):
    """True where a loss (g/ha) reaches `pct` percent of the dose `rate_kgha` (kg/ha): the one test for a high-loss day.

    `pct` percent of a dose in kg/ha is 10 x pct x rate in g/ha (0.1 % of 2.4 kg/ha = 2.4 g/ha). A loss exactly at
    the limit counts as high; the tiny tolerance stops rounding (2.4 >= 2.4000000000000004) from deciding.
    Works on numbers and on arrays.
    """
    return np.asarray(loss_gha, dtype=float) >= 10.0 * np.asarray(pct, dtype=float) * np.asarray(rate_kgha, dtype=float) * (1 - 1e-9)


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def split_by_weather(met_hash: pd.Series) -> pd.Series:
    """'train' / 'val' / 'test' per row, decided by the weather file (70 / 10 / 20 %)."""
    codes = met_hash.astype(str)
    bucket = codes.map({h: int(h, 16) % 10 for h in codes.unique()})
    return pd.Series(np.select([bucket < 2, bucket == 2], ["test", "val"], "train"), index=met_hash.index)


TEST_APP_YEARS = (1992, 1996)      # application years (1 March - end of February) kept out of training
VAL_APP_YEARS = (1994,)
SPLITS = ("train", "val", "test", "test_seen_years", "unused")


def split_rows(met_hash: pd.Series, dates: pd.Series) -> pd.Series:
    """Split by weather file AND by application year.

    Why both: the 695 weather files are neighbouring grid cells of the same decade, so a
    test file nearly always has a twin in the training files with the same storms on the
    same days (daily-rain correlation > 0.9). Holding out whole years as well makes the
    test storms truly unseen.

        train            training files, training years
        val              non-test files, validation year (unseen year; used for early stopping)
        test             test files, test years            <- the honest score
        test_seen_years  test files, training years        <- easier, for comparison
        unused           the rest
    """
    from .quality import app_year

    files = split_by_weather(met_hash).to_numpy()
    year = app_year(pd.DatetimeIndex(dates))
    y_test, y_val = np.isin(year, TEST_APP_YEARS), np.isin(year, VAL_APP_YEARS)
    y_train = ~y_test & ~y_val
    label = np.select(
        [(files == "train") & y_train, (files != "test") & y_val, (files == "test") & y_test, (files == "test") & y_train],
        ["train", "val", "test", "test_seen_years"], "unused")
    return pd.Series(label, index=met_hash.index)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def fit_decay_baseline(runoff_mm, days_since_app, loss_gha) -> tuple[float, float]:
    """loss = a * runoff * exp(-k * days_since_app): straight line in log space on runoff days."""
    m = (runoff_mm > 0) & (loss_gha > 0) & np.isfinite(days_since_app)
    slope, intercept = np.polyfit(days_since_app[m], np.log(loss_gha[m] / runoff_mm[m]), 1)
    return float(np.exp(intercept)), float(-slope)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
RUNOFF_PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "rmse"}
# The concentration model is trained on the amount itself (g/ha per mm), weighted by the mm of
# runoff, so that its errors are counted in g/ha lost. An earlier version was trained on the
# logarithm; that made small values very accurate but underestimated the large ones that matter.
CONC_PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "tweedie", "num_leaves": 31}
CLF_PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03}
BASE_PARAMS = {"learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.8,
               "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 0}
# Small trees on purpose: millions of rows, but only ten years of regional weather behind them.


def _fit(params: dict, Xtr, ytr, Xva=None, yva=None, rounds: int = 1500, patience: int = 40,
         wtr=None, wva=None) -> lgb.Booster:
    """Train with early stopping on (Xva, yva); without a validation set, train exactly `rounds` trees."""
    dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=False)
    if Xva is None:
        return lgb.train({**BASE_PARAMS, **params}, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr)
    return lgb.train({**BASE_PARAMS, **params}, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(patience, verbose=False)])


def _conc_rows(d: pd.DataFrame) -> pd.DataFrame:
    return d[d["pest_clean"] & (d["runoff_mm"] > 0)]


def _rate(d: pd.DataFrame) -> np.ndarray:
    """Dose of the last spraying in kg/ha (the delivered dose for tables made before doses varied)."""
    if "app_rate_kgha" in d.columns:
        return d["app_rate_kgha"].to_numpy(dtype=float)
    return np.full(len(d), DEFAULT_RATE_KGHA)


def _water(d: pd.DataFrame) -> pd.DataFrame:
    """One run per field: rain and runoff are identical in all copies of a field."""
    return d[d["water_row"]] if "water_row" in d.columns else d


def _conc(d: pd.DataFrame) -> pd.Series:
    """Pesticide lost per mm of runoff water and per kg/ha sprayed (g/ha per mm per kg/ha).

    Dividing by the dose makes one model usable for every dose: in PRZM the loss is nearly
    proportional to the dose. The small rest is left to the dose feature.
    """
    return (d["loss_gha"] / (d["runoff_mm"] * _rate(d))).clip(lower=0)


def predict_loss(conc: lgb.Booster, rows: pd.DataFrame, runoff_mm) -> np.ndarray:
    """Pesticide loss in g/ha: runoff (mm) x what one mm carries per kg/ha sprayed x the dose."""
    return np.asarray(runoff_mm, dtype=float) * conc.predict(rows[CONC_FEATURES]) * _rate(rows)


def conc_per_mm(meta: dict, raw_prediction, rate_kgha) -> np.ndarray:
    """Turn the output of a saved concentration model into g/ha per mm of runoff, for a given dose.

    Models saved since the dose varies predict per kg/ha sprayed. Older ones were trained at the
    single delivered dose; for another dose their result is scaled in proportion.
    """
    raw = np.asarray(raw_prediction, dtype=float)
    rate = np.asarray(rate_kgha, dtype=float)
    kind = meta.get("conc_output")
    if kind == CONC_OUTPUT:
        return raw * rate
    if kind != "g_per_ha_per_mm":                       # the very first models predicted log10
        raw = 10 ** raw
    return raw * rate / DEFAULT_RATE_KGHA


def spray_window(app_doy) -> np.ndarray:
    """Rough season of the last spraying, from its day of the year."""
    d = np.asarray(app_doy, dtype=float)
    return np.select([(d >= 32) & (d <= 121), (d >= 274) & (d <= 335)], ["spring (Feb-Apr)", "autumn (Oct-Nov)"], "other")


def _leaf(n_rows: int, most: int) -> int:
    return min(most, max(20, n_rows // 200))


def fit_runoff(tr, va=None, rounds: int = 1500) -> lgb.Booster:
    tr, va = _water(tr), (None if va is None else _water(va))
    p = {**RUNOFF_PARAMS, "min_data_in_leaf": _leaf(len(tr), 2000)}
    if va is None:
        return _fit(p, tr[RUNOFF_FEATURES], tr["runoff_mm"], rounds=rounds)
    return _fit(p, tr[RUNOFF_FEATURES], tr["runoff_mm"], va[RUNOFF_FEATURES], va["runoff_mm"], rounds)


def fit_conc(tr, va=None, rounds: int = 1500) -> lgb.Booster:
    c = _conc_rows(tr)
    p = {**CONC_PARAMS, "min_data_in_leaf": _leaf(len(c), 200)}
    if va is None:
        return _fit(p, c[CONC_FEATURES], _conc(c), rounds=rounds, wtr=c["runoff_mm"])
    v = _conc_rows(va)
    return _fit(p, c[CONC_FEATURES], _conc(c), v[CONC_FEATURES], _conc(v), rounds, wtr=c["runoff_mm"], wva=v["runoff_mm"])


MAX_CLASSIFIER_ROWS = 6_000_000     # above this, days without high loss are thinned out at random


def fit_classifier(tr, va=None, rounds: int = 1500) -> lgb.Booster:
    c = tr[tr["pest_clean"]]
    if len(c) > MAX_CLASSIFIER_ROWS:
        pos = c["high_loss"].to_numpy(dtype=bool)
        keep = pos | (np.random.default_rng(0).random(len(c)) < (MAX_CLASSIFIER_ROWS - pos.sum()) / max(1, (~pos).sum()))
        c = c[keep]
    if va is None:
        return _fit(CLF_PARAMS, c[CLASSIFIER_FEATURES], c["high_loss"].astype(int), rounds=rounds)
    v = va[va["pest_clean"]]
    return _fit(CLF_PARAMS, c[CLASSIFIER_FEATURES], c["high_loss"].astype(int),
                v[CLASSIFIER_FEATURES], v["high_loss"].astype(int), rounds, patience=100)


def load_features(path: str | Path) -> pd.DataFrame:
    """Read the feature table without holding two copies of it while it is converted."""
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pandas(split_blocks=True, self_destruct=True)


def _fit_models(t: pd.DataFrame, tr: np.ndarray, va: np.ndarray | None, rounds) -> tuple[lgb.Booster, lgb.Booster, lgb.Booster]:
    """Fit the runoff, concentration and high-loss models on the rows of `t` marked by `tr`.

    tr, va: yes/no per row of `t` (va = rows that decide when to stop; None = fixed number of trees).
    rounds: one number for all three models, or a dict with "runoff", "conc" and "high_loss".
    Each model is given only the rows it uses, cut straight from `t`. The table can have tens of
    millions of rows, and a copy of "all training rows" for every step does not fit into memory.
    """
    n = rounds if isinstance(rounds, dict) else {"runoff": rounds, "conc": rounds, "high_loss": rounds}
    water = t["water_row"].to_numpy(dtype=bool) if "water_row" in t.columns else np.ones(len(t), dtype=bool)
    clean = t["pest_clean"].to_numpy(dtype=bool)
    wet = (t["runoff_mm"] > 0).to_numpy()
    have = lambda cols: [c for c in dict.fromkeys(cols) if c in t.columns]      # noqa: E731
    r_cols = have(RUNOFF_FEATURES + ["runoff_mm"])                               # only the columns a model reads
    c_cols = have(CONC_FEATURES + ["runoff_mm", "loss_gha", "pest_clean"])
    k_cols = have(CLASSIFIER_FEATURES + ["high_loss", "pest_clean"])
    part = lambda mask, extra, cols: None if mask is None else t.loc[mask & extra, cols]      # noqa: E731
    runoff = fit_runoff(t.loc[tr & water, r_cols], part(va, water, r_cols), n["runoff"])
    conc = fit_conc(t.loc[tr & clean & wet, c_cols], part(va, clean & wet, c_cols), n["conc"])
    rows = np.flatnonzero(tr & clean)
    if len(rows) > MAX_CLASSIFIER_ROWS:                 # keep every high-loss day, thin out the others
        pos = t["high_loss"].to_numpy(dtype=bool)[rows]
        keep = pos | (np.random.default_rng(0).random(len(rows)) < (MAX_CLASSIFIER_ROWS - pos.sum()) / max(1, (~pos).sum()))
        rows = rows[keep]
    clf = fit_classifier(t.iloc[rows][k_cols], part(va, clean, k_cols), n["high_loss"])
    return runoff, conc, clf


def train_all(features_path: str | Path = "data/processed/features.parquet", model_dir: str | Path = "models",
              results: str | Path = "docs/results", figures: str | Path = "docs/figures",
              rounds: int = 1500) -> dict:
    """Train the three models, evaluate them on held-out weather files AND held-out years, save everything."""
    t = load_features(features_path)
    t["split"] = pd.Categorical(split_rows(t["met_hash"], t["date"]))
    is_tr, is_va = (t["split"] == "train").to_numpy(), (t["split"] == "val").to_numpy()
    clean, wet = t["pest_clean"].to_numpy(dtype=bool), (t["runoff_mm"] > 0).to_numpy()
    high = t["high_loss"].to_numpy(dtype=bool)
    model_dir, results = Path(model_dir), Path(results)
    model_dir.mkdir(parents=True, exist_ok=True); results.mkdir(parents=True, exist_ok=True)
    count = lambda col: {s: int(t.loc[t["split"] == s, col].nunique()) for s in SPLITS}  # noqa: E731
    metrics: dict = {"split": {"test_app_years": list(TEST_APP_YEARS), "val_app_years": list(VAL_APP_YEARS),
                               "rows": t["split"].value_counts().to_dict(),
                               "weather_files": count("met_hash"), "runs": count("run")},
                     "high_loss_threshold_gha": HIGH_LOSS_GHA}

    # ---------------- Models for the evaluation (trained without the held-out years) ----
    water = t["water_row"].to_numpy(dtype=bool) if "water_row" in t.columns else np.ones(len(t), dtype=bool)
    log.info("training on %d rain-day rows: %d for runoff (one run per field), %d runoff days for the concentration, "
             "%d for the classifier (%d high-loss days)", int(is_tr.sum()), int((is_tr & water).sum()),
             int((is_tr & clean & wet).sum()), int((is_tr & clean).sum()), int((is_tr & clean & high).sum()))
    runoff, conc, clf = _fit_models(t, is_tr, is_va, rounds)
    ctr = t.loc[is_tr & clean & wet, [c for c in ("runoff_mm", "days_since_app", "loss_gha", "app_rate_kgha") if c in t.columns]]
    a, k = fit_decay_baseline(ctr["runoff_mm"].to_numpy(), ctr["days_since_app"].to_numpy(),
                              ctr["loss_gha"].to_numpy() / _rate(ctr))
    del ctr
    neg_rows = np.flatnonzero(is_tr & clean & ~high)
    neg_rows = np.random.default_rng(0).choice(neg_rows, min(300_000, len(neg_rows)), replace=False)
    lr_train = t.iloc[np.concatenate([np.flatnonzero(is_tr & clean & high), neg_rows])]
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    logreg.fit(lr_train[CLASSIFIER_FEATURES], lr_train["high_loss"])
    del lr_train
    cl_va = t.loc[is_va & clean, CLASSIFIER_FEATURES + ["high_loss"]]
    threshold = _best_f1_threshold(cl_va["high_loss"].to_numpy(), clf.predict(cl_va[CLASSIFIER_FEATURES]))
    del cl_va
    metrics["trees"] = {"runoff": runoff.num_trees(), "conc": conc.num_trees(), "high_loss": clf.num_trees()}
    metrics["loss_baseline_fit"] = {"a_g_per_ha_per_mm_per_kg_applied": a, "k_per_day": k,
                                    "half_life_days": float(np.log(2) / k)}

    # ---------------- Evaluation ---------------------------------------------
    def evaluate(te: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
        te = te.copy()
        te["runoff_pred"] = runoff.predict(te[RUNOFF_FEATURES])
        te["runoff_cn"] = te["cn_runoff_mm"]
        tc = te[te["pest_clean"]].copy()
        conc_pred = conc.predict(tc[CONC_FEATURES]) * _rate(tc)         # g/ha per mm of runoff
        tc["loss_pred"] = tc["runoff_pred"] * conc_pred                 # full surrogate: no PRZM output used
        tc["loss_pred_true_runoff"] = tc["runoff_mm"] * conc_pred       # diagnostic: chemistry stage alone
        tc["loss_base"] = a * tc["runoff_cn"] * np.exp(-k * tc["days_since_app"]) * _rate(tc)
        y = tc["high_loss"].to_numpy()
        scores = {"rain_today_rule": tc["rain_mm"].to_numpy(),
                  "logistic_regression": logreg.predict_proba(tc[CLASSIFIER_FEATURES])[:, 1],
                  "gradient_boosting": clf.predict(tc[CLASSIFIER_FEATURES]),
                  "surrogate_predicted_loss": tc["loss_pred"].to_numpy()}
        hit = scores["gradient_boosting"] >= threshold
        sur_hit = scores["surrogate_predicted_loss"] >= HIGH_LOSS_GHA
        alarm = lambda h: {"alarms": int(h.sum()), "precision": float(y[h].mean()) if h.any() else 0.0,  # noqa: E731
                           "recall": float(h[y].mean()) if y.any() else 0.0,
                           "share_of_loss_on_alarm_days": float(tc.loc[h, "loss_gha"].sum() / tc["loss_gha"].sum())}
        m = {
            "rows": int(len(te)), "rows_with_trusted_pesticide": int(len(tc)),
            "runoff": {"surrogate": _regression_scores(te["runoff_mm"], te["runoff_pred"], te["run"]),
                       "curve_number_baseline": _regression_scores(te["runoff_mm"], te["runoff_cn"], te["run"])},
            "loss": {"surrogate": _loss_scores(tc, "loss_pred"),
                     "chemistry_stage_alone": _loss_scores(tc, "loss_pred_true_runoff"),
                     "decay_x_curve_number_baseline": _loss_scores(tc, "loss_base")},
            "high_loss": {**{name: _classification_scores(y, s) for name, s in scores.items()},
                          "positives": int(y.sum()), "positive_rate": float(y.mean()),
                          "alarms_gradient_boosting": {"threshold": float(threshold), **alarm(hit)},
                          "alarms_surrogate_at_1_gha": alarm(sur_hit)},
        }
        return m, te, tc, scores

    test = t[t["split"] == "test"]
    strict, te, tc, scores = evaluate(test)
    metrics.update({k: strict[k] for k in ("runoff", "loss", "high_loss")})
    metrics["strict_test_rows"] = {k: strict[k] for k in ("rows", "rows_with_trusted_pesticide")}
    # the same scores for each held-out year on its own: shows how much they move from year to year
    from .quality import app_year
    test_year = app_year(pd.DatetimeIndex(test["date"]))
    metrics["by_test_year"] = {}
    for y in sorted(set(test_year)):
        m = evaluate(test[test_year == y])[0]
        metrics["by_test_year"][int(y)] = {
            "runoff_r2_daily": m["runoff"]["surrogate"]["r2_daily"],
            "runoff_r2_daily_curve_number": m["runoff"]["curve_number_baseline"]["r2_daily"],
            "loss_r2_daily": m["loss"]["surrogate"]["r2_daily"],
            "loss_total_ratio": m["loss"]["surrogate"]["total_loss_ratio_pred_over_true"],
            "high_loss_days": m["high_loss"]["positives"],
            "high_loss_pr_auc_surrogate": m["high_loss"]["surrogate_predicted_loss"]["pr_auc"],
            "high_loss_pr_auc_gradient_boosting": m["high_loss"]["gradient_boosting"]["pr_auc"]}
    seen = t[t["split"] == "test_seen_years"]
    if len(seen):
        metrics["seen_years"] = evaluate(seen)[0]

    # ---------------- SHAP (which conditions drive the classifier) -----------
    sample = pd.concat([tc.sample(min(60_000, len(tc)), random_state=0), tc[tc["high_loss"]]])
    sample = sample[~sample.index.duplicated()]
    contrib = clf.predict(sample[CLASSIFIER_FEATURES], pred_contrib=True)[:, :-1]
    shap_rank = pd.Series(np.abs(contrib).mean(axis=0), CLASSIFIER_FEATURES).sort_values(ascending=False)
    metrics["shap_mean_abs"] = shap_rank.round(4).head(12).to_dict()

    # ---------------- speed ---------------------------------------------------
    one_run = t[t["run"] == t["run"].iloc[0]]
    t0 = time.perf_counter()
    for _ in range(20):
        runoff.predict(one_run[RUNOFF_FEATURES]); conc.predict(one_run[CONC_FEATURES])
    metrics["speed"] = {"surrogate_seconds_per_10_year_run": (time.perf_counter() - t0) / 20,
                        "przm_seconds_per_run_from_logs": "about 2-4"}

    # ---------------- risk calendar ------------------------------------------
    calendar = risk_calendar(t[t["pest_clean"]])
    calendar["by_month"].to_csv(results / "risk_calendar_month.csv")
    calendar["by_rain_and_weeks"].to_csv(results / "risk_by_rain_and_weeks_since_spraying.csv")
    for key, table in risk_by_share_of_dose(t[t["pest_clean"]]).items():      # the same with the limit as a share of the dose
        table.to_csv(results / RISK_FILES[key], index=False)
    by_spray = loss_by_spray_date(t[t["pest_clean"]])
    by_spray.to_csv(results / "loss_by_spray_date.csv")
    after = loss_after_spraying(t[t["pest_clean"]])
    if not after.empty:
        after.to_csv(results / "loss_after_spraying.csv")
    from .figures import spray_date_figure
    spray_date_figure(by_spray, Path(figures))

    # ---------------- Final models: all weather files, all years -------------
    # The models above exist only to be tested. The models that are saved and used by the
    # what-if tool are trained again on everything, with the number of trees found above
    # (plus 10 %, because there is more data). Their expected accuracy is the leave-one-
    # year-out score (`train --cv`); they cannot be tested themselves, as no data is left over.
    more = lambda b: int(round(1.1 * b.num_trees()))  # noqa: E731
    log.info("training the final models on all %d rows", len(t))
    f_runoff, f_conc, f_clf = _fit_models(t, np.ones(len(t), dtype=bool), None,
                                          {"runoff": more(runoff), "conc": more(conc), "high_loss": more(clf)})
    final = {"runoff": f_runoff, "conc": f_conc, "high_loss": f_clf}
    for name, booster in final.items():
        booster.save_model(model_dir / MODEL_FILES[name])
    metrics["final_models"] = {"trained_on": "all weather files, all years", "rain_day_rows": int(len(t)),
                               "rain_day_rows_one_run_per_field": int(len(_water(t))),
                               "runoff_days_with_trusted_pesticide": int((clean & wet).sum()),
                               "trees": {n: b.num_trees() for n, b in final.items()}}
    tr = t                                             # feature ranges below describe the final training data

    meta = {"runoff_features": RUNOFF_FEATURES, "conc_features": CONC_FEATURES,
            "classifier_features": CLASSIFIER_FEATURES, "high_loss_threshold_gha": HIGH_LOSS_GHA,
            "conc_floor": CONC_FLOOR, "conc_output": CONC_OUTPUT,
            "trained_on": {"application": "Flufenacet on winter cereals, FOCUS R1",
                           "doses_kgha": sorted(float(x) for x in np.unique(np.round(_rate(tr[tr["pest_clean"]]), 3))),
                           "spray_day_of_year": [int(tr["app_doy"].min()), int(tr["app_doy"].max())],
                           "spray_days_seen": sorted(int(x) for x in tr["app_doy"].dropna().unique()),
                           "feature_ranges": {c: [float(tr[c].quantile(0.001)), float(tr[c].quantile(0.999))]
                                              for c in CLASSIFIER_FEATURES}}}
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (results / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    from .figures import model_figures
    model_figures(te, tc, scores, shap_rank, sample, contrib, calendar, Path(figures))
    return metrics


# --------------------------------------------------------------------------- #
# Leave-one-year-out evaluation
# --------------------------------------------------------------------------- #
def cv_keys(met_hash, dates) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the weather-file group ('train' / 'val' / 'test') and the application year."""
    from .quality import app_year

    return split_by_weather(pd.Series(met_hash)).to_numpy(), app_year(pd.DatetimeIndex(dates))


def cv_years(year: np.ndarray, clean: np.ndarray) -> list[int]:
    """The years held out one at a time: every application year with at least 2 % of the trusted rows."""
    with_data = pd.Series(year[clean]).value_counts()
    return sorted(int(y) for y in with_data.index[with_data >= 0.02 * with_data.sum()])


def cv_folds(files: np.ndarray, year: np.ndarray, years: list[int]):
    """The folds of the leave-one-year-out test, one per year in `years`: (year, is_tr, is_va, is_te).

    Train on the training weather files in all other years; the year after the held-out one (the
    first year after the last) decides when to stop, on every weather file except the test files;
    test on the test weather files of the held-out year. `yearly_cv` and `hurdle.hurdle_cv` both
    use this, so their folds cannot drift apart.
    """
    for y in years:
        stop_year = years[(years.index(y) + 1) % len(years)]
        yield (y, (files == "train") & (year != y) & (year != stop_year), (files != "test") & (year == stop_year),
               (files == "test") & (year == y))


def yearly_cv(features_path: str | Path = "data/processed/features.parquet",
              results: str | Path = "docs/results", figures: str | Path = "docs/figures",
              rounds: int = 1500) -> dict:
    """How well do the models do on a year they have never seen? Answered once per year.

    For each application year Y: train on the training weather files in all other years
    (the year after Y decides when to stop training), test on the test weather files in Y.
    Scores differ a lot between years because a year holds only a handful of storms, so
    the honest summary is the pooled score over all held-out years plus the range.
    """
    t = load_features(features_path)
    files, year = cv_keys(t["met_hash"], t["date"])
    clean, wet = t["pest_clean"].to_numpy(dtype=bool), (t["runoff_mm"] > 0).to_numpy()
    years = cv_years(year, t["pest_clean"].to_numpy())
    rows, pooled = [], []
    for y, is_tr, is_va, is_te in cv_folds(files, year, years):
        te = t[is_te].copy()
        runoff, conc, clf = _fit_models(t, is_tr, is_va, rounds)
        ctr = t.loc[is_tr & clean & wet, [c for c in ("runoff_mm", "days_since_app", "loss_gha", "app_rate_kgha") if c in t.columns]]
        a, k = fit_decay_baseline(ctr["runoff_mm"].to_numpy(), ctr["days_since_app"].to_numpy(),
                                  ctr["loss_gha"].to_numpy() / _rate(ctr))
        del ctr

        te["runoff_pred"] = runoff.predict(te[RUNOFF_FEATURES])
        tc = te[te["pest_clean"]].copy()
        tc["loss_pred"] = predict_loss(conc, tc, tc["runoff_pred"])
        tc["loss_base"] = a * tc["cn_runoff_mm"] * np.exp(-k * tc["days_since_app"]) * _rate(tc)
        tc["clf_score"] = clf.predict(tc[CLASSIFIER_FEATURES])
        tc["year"] = y
        pos = tc["high_loss"].to_numpy()
        alarm = (tc["loss_pred"] >= HIGH_LOSS_GHA).to_numpy()
        ap = lambda s: float(average_precision_score(pos, s)) if pos.any() else np.nan  # noqa: E731
        rows.append({
            "test_year": y, "rain_days": len(te),
            "runoff_r2": r2_score(te["runoff_mm"], te["runoff_pred"]),
            "runoff_r2_curve_number": r2_score(te["runoff_mm"], te["cn_runoff_mm"]),
            "loss_r2": r2_score(tc["loss_gha"], tc["loss_pred"]),
            "loss_r2_baseline": r2_score(tc["loss_gha"], tc["loss_base"]),
            "loss_total_pred_over_true": tc["loss_pred"].sum() / tc["loss_gha"].sum(),
            "high_loss_days": int(pos.sum()),
            "storm_dates_with_high_loss": int(tc.loc[pos, "date"].nunique()),
            "pr_auc_surrogate": ap(tc["loss_pred"]), "pr_auc_classifier": ap(tc["clf_score"]),
            "pr_auc_rain_rule": ap(tc["rain_mm"]),
            "alarm_precision": float(pos[alarm].mean()) if alarm.any() else np.nan,
            "alarm_recall": float(alarm[pos].mean()) if pos.any() else np.nan,
        })
        pooled.append(tc[["year", "date", "run", "rain_mm", "runoff_mm", "runoff_pred", "cn_runoff_mm", "loss_gha",
                          "loss_pred", "loss_base", "clf_score", "high_loss", "app_doy", "app_rate_kgha"]])
        log.info("cv year %d: runoff R2 %.3f, loss R2 %.3f, PR-AUC %.3f (%d high-loss days)", y,
                 rows[-1]["runoff_r2"], rows[-1]["loss_r2"], rows[-1]["pr_auc_surrogate"], rows[-1]["high_loss_days"])

    by_year = pd.DataFrame(rows).set_index("test_year")
    P = pd.concat(pooled, ignore_index=True)
    pos = P["high_loss"].to_numpy()
    alarm = (P["loss_pred"] >= HIGH_LOSS_GHA).to_numpy()
    rng = lambda c: [float(by_year[c].min()), float(by_year[c].max())]  # noqa: E731
    summary = {
        "held_out_years": years, "rows_scored": int(len(P)), "high_loss_days": int(pos.sum()),
        "storm_dates_with_high_loss": int(P.loc[pos, "date"].nunique()),
        "pooled": {
            "runoff_r2": float(r2_score(P["runoff_mm"], P["runoff_pred"])),
            "runoff_r2_curve_number": float(r2_score(P["runoff_mm"], P["cn_runoff_mm"])),
            "loss_r2": float(r2_score(P["loss_gha"], P["loss_pred"])),
            "loss_r2_baseline": float(r2_score(P["loss_gha"], P["loss_base"])),
            "loss_total_pred_over_true": float(P["loss_pred"].sum() / P["loss_gha"].sum()),
            "pr_auc_surrogate": float(average_precision_score(pos, P["loss_pred"])),
            "pr_auc_classifier": float(average_precision_score(pos, P["clf_score"])),
            "pr_auc_rain_rule": float(average_precision_score(pos, P["rain_mm"])),
            "alarm_at_1_gha": {"alarms": int(alarm.sum()), "precision": float(pos[alarm].mean()),
                               "recall": float(alarm[pos].mean())},
        },
        "range_over_years": {c: rng(c) for c in ("runoff_r2", "runoff_r2_curve_number", "loss_r2",
                                                 "loss_total_pred_over_true", "pr_auc_surrogate",
                                                 "pr_auc_classifier", "alarm_recall")},
        "years_surrogate_runoff_beats_formula": int((by_year["runoff_r2"] > by_year["runoff_r2_curve_number"]).sum()),
        # the same scores for each kind of spraying; with one spray date and one dose there is one group each
        "by_spray_window": _group_scores(P, pd.Series(spray_window(P["app_doy"]), index=P.index)),
        "by_dose_kgha": _group_scores(P, P["app_rate_kgha"].round(3).astype(str)),
        # the same alarm with a high-loss day defined as a share of the dose instead of a fixed g/ha
        "alarm_by_share_of_dose": alarm_by_share_of_dose(P),
    }
    results = Path(results); results.mkdir(parents=True, exist_ok=True)
    # the held-out predictions themselves (data, not for the repository): any other limit can be scored from them
    fp = Path(features_path)
    P.to_parquet(fp.with_name(f"{fp.stem}_cv_predictions.parquet"), index=False)
    by_year.round(4).to_csv(results / "cv_by_year.csv")
    (results / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    from .figures import cv_figure
    cv_figure(by_year, Path(figures))
    return summary


def _group_scores(P: pd.DataFrame, group: pd.Series) -> dict:
    """Loss and alarm scores of the pooled held-out rows, separately for each group."""
    out = {}
    for name, g in P.groupby(group.to_numpy()):
        pos = g["high_loss"].to_numpy(dtype=bool)
        alarm = (g["loss_pred"] >= HIGH_LOSS_GHA).to_numpy()
        out[str(name)] = {
            "rows": int(len(g)), "high_loss_days": int(pos.sum()),
            "loss_r2": float(r2_score(g["loss_gha"], g["loss_pred"])) if len(g) > 1 else None,
            "loss_total_pred_over_true": float(g["loss_pred"].sum() / g["loss_gha"].sum()) if g["loss_gha"].sum() > 0 else None,
            "pr_auc_surrogate": float(average_precision_score(pos, g["loss_pred"])) if pos.any() else None,
            "alarm_precision": float(pos[alarm].mean()) if alarm.any() else None,
            "alarm_recall": float(alarm[pos].mean()) if pos.any() else None,
        }
    return out


def alarm_by_share_of_dose(P: pd.DataFrame, limits_pct=SHARE_OF_DOSE_LIMITS_PCT) -> dict:
    """Alarm scores when a high-loss day is a share of the applied dose, not a fixed amount in g/ha.

    A fixed limit means something different for every dose: 1 g/ha is 0.04 % of 2.4 kg/ha but 0.4 % of
    0.24 kg/ha. Here a day counts as high-loss when PRZM lost at least `limit` percent of the last dose,
    and the alarm goes off when the predicted loss reaches the same amount. No model is refitted for
    this; only the predicted loss amount is used. Scores for all rows, for each dose and, where the
    columns `year` and `app_doy` are there, for each held-out year and each spray window.
    """
    rate = _rate(P)
    true, pred = P["loss_gha"].to_numpy(dtype=float), P["loss_pred"].to_numpy(dtype=float)
    groups = {}
    if "app_rate_kgha" in P.columns:
        groups["by_dose_kgha"] = P["app_rate_kgha"].round(3).astype(str).to_numpy()
    if "year" in P.columns:
        groups["by_year"] = P["year"].astype(int).astype(str).to_numpy()
    if "app_doy" in P.columns:
        groups["by_spray_window"] = np.asarray(spray_window(P["app_doy"])).astype(str)

    def scores(pos, alarm):
        return {"high_loss_days": int(pos.sum()), "alarms": int(alarm.sum()),
                "precision": float(pos[alarm].mean()) if alarm.any() else None,
                "recall": float(alarm[pos].mean()) if pos.any() else None}

    out = {}
    for pct in limits_pct:
        pos, alarm = is_high_loss(true, rate, pct), is_high_loss(pred, rate, pct)
        entry = scores(pos, alarm)
        for name, g in groups.items():
            entry[name] = {k: scores(pos[g == k], alarm[g == k]) for k in sorted(set(g))}
        out[f"{pct:g}"] = entry
    return out


def rescore_alarms(predictions_path: str | Path, results: str | Path = "docs/results") -> dict:
    """Score the share-of-dose alarm again from the saved held-out predictions of `yearly_cv`.

    Writes the table into `cv_summary.json` (entry `alarm_by_share_of_dose`) without training anything,
    so another set of limits or groups costs seconds instead of an hour.
    """
    P = pd.read_parquet(predictions_path, columns=["year", "app_doy", "app_rate_kgha", "loss_gha", "loss_pred"])
    path = Path(results) / "cv_summary.json"
    summary = json.loads(path.read_text())
    summary["alarm_by_share_of_dose"] = alarm_by_share_of_dose(P)
    path.write_text(json.dumps(summary, indent=2))
    return summary["alarm_by_share_of_dose"]


def loss_by_spray_date(clean: pd.DataFrame) -> pd.DataFrame:
    """What PRZM itself says about the spray date: share of the dose lost, by half-month of spraying.

    One "season" is one spraying and everything that follows it until the next one. Seasons that
    are cut off by the end of the simulation (shorter than 300 days) are left out.
    """
    need = {"app_season", "app_doy", "app_rate_kgha"}
    if not need <= set(clean.columns):
        return pd.DataFrame()
    s = _kept_seasons(clean, loss_gha=("loss_gha", "sum"), high_loss_days=("high_loss", "sum"))
    if s.empty:
        return pd.DataFrame()
    s["pct_of_dose_lost"] = 100 * s["loss_gha"] / (1000 * s["rate"])
    out = s.groupby("sprayed").agg(seasons=("loss_gha", "size"), mean_pct_of_dose_lost=("pct_of_dose_lost", "mean"),
                                   median_pct_of_dose_lost=("pct_of_dose_lost", "median"),
                                   p90_pct_of_dose_lost=("pct_of_dose_lost", lambda x: x.quantile(0.9)),
                                   mean_loss_gha=("loss_gha", "mean"))
    return out.round(4)


def _kept_seasons(clean: pd.DataFrame, **aggs) -> pd.DataFrame:
    """One row per season (run, app_season) that lasts at least 300 days, with its half-month of spraying.

    Extra named aggregations (as in `DataFrame.agg`) can be passed in `aggs`.
    """
    g = clean.groupby(["run", "app_season"], observed=True)
    s = g.agg(app_doy=("app_doy", "first"), rate=("app_rate_kgha", "first"),
              last_day=("days_since_app", "max"), **aggs)
    s = s[s["last_day"] >= 300].copy()
    if s.empty:
        return s
    # the real date: day of the year counted in the year of the spraying (leap years shift it by one)
    year = s.index.get_level_values("app_season").astype(int)
    when = pd.Series(pd.to_datetime({"year": year, "month": 1, "day": 1}).to_numpy(), index=s.index) \
        + pd.to_timedelta(s["app_doy"] - 1, unit="D")
    s["sprayed"] = when.dt.strftime("%m %b ") + np.where(when.dt.day <= 15, "1-15", "16-end")
    return s


def loss_after_spraying(clean: pd.DataFrame, periods=((0, 30), (31, 120), (121, None))) -> pd.DataFrame:
    """When after the spraying is the dose lost? Rain, runoff and loss per season, by period after spraying.

    Same seasons and the same half-month label as `loss_by_spray_date`. Sums are divided by the number
    of seasons, so each value is the mean of one season (a season without rain in a period counts as 0).
    """
    need = {"run", "app_season", "app_doy", "app_rate_kgha", "days_since_app", "loss_gha", "runoff_mm",
            "rain_mm", "cn_today"}
    if not need <= set(clean.columns):
        return pd.DataFrame()
    s = _kept_seasons(clean)
    if s.empty:
        return pd.DataFrame()
    labels = [f"{lo}-{hi}" if hi is not None else f"{lo}+" for lo, hi in periods]
    days = clean["days_since_app"].to_numpy()
    inside = [(days >= lo) & (days <= (np.inf if hi is None else hi)) for lo, hi in periods]
    codes = np.select(inside, range(len(periods)), -1)           # -1: in no period, dropped below
    rows = clean[["run", "app_season", "rain_mm", "runoff_mm", "cn_today"]].assign(
        pct=100 * clean["loss_gha"].to_numpy() / (1000 * clean["app_rate_kgha"].to_numpy()),
        days_after_spraying=pd.Categorical.from_codes(codes, labels))
    p = rows.groupby(["run", "app_season", "days_after_spraying"], observed=True).agg(
        rain_mm=("rain_mm", "sum"), runoff_mm=("runoff_mm", "sum"), pct_of_dose_lost=("pct", "sum"),
        cn_sum=("cn_today", "sum"), cn_n=("cn_today", "count"))
    del rows
    # keep only the long seasons, and give each its half-month
    p = p.reset_index().merge(s[["sprayed"]].reset_index(), on=["run", "app_season"], how="inner")
    out = p.groupby(["sprayed", "days_after_spraying"], observed=True)[
        ["rain_mm", "runoff_mm", "pct_of_dose_lost", "cn_sum", "cn_n"]].sum()
    full = pd.MultiIndex.from_product([sorted(s["sprayed"].unique()), pd.CategoricalIndex(labels, categories=labels)],
                                      names=["sprayed", "days_after_spraying"])
    out = out.reindex(full)
    out[["rain_mm", "runoff_mm", "pct_of_dose_lost", "cn_n"]] = \
        out[["rain_mm", "runoff_mm", "pct_of_dose_lost", "cn_n"]].fillna(0)
    seasons = s.groupby("sprayed").size()
    out.insert(0, "seasons", seasons.reindex(out.index.get_level_values("sprayed")).to_numpy())
    for c in ("rain_mm", "runoff_mm", "pct_of_dose_lost"):
        out[c] = out[c] / out["seasons"]
    out["curve_number"] = out["cn_sum"] / out["cn_n"].where(out["cn_n"] > 0)
    out["pct_of_dose_per_mm_runoff"] = out["pct_of_dose_lost"] / out["runoff_mm"].where(out["runoff_mm"] > 0)
    out = out.drop(columns=["cn_sum", "cn_n"])
    out.index = out.index.set_levels(out.index.levels[1].astype(str), level=1)
    return out.round(4)


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def _regression_scores(y, p, runs) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    tot = pd.DataFrame({"y": y, "p": p, "run": np.asarray(runs)}).groupby("run", observed=True)[["y", "p"]].sum()
    rel = (tot["p"] - tot["y"]).abs() / tot["y"].clip(lower=1e-9)
    return {"r2_daily": float(r2_score(y, p)), "rmse_mm": float(np.sqrt(np.mean((y - p) ** 2))),
            "r2_run_totals": float(r2_score(tot["y"], tot["p"])),
            "median_abs_error_of_run_total_pct": float(100 * rel.median())}


def _loss_scores(d: pd.DataFrame, col: str) -> dict:
    y, p = d["loss_gha"].to_numpy(float), d[col].to_numpy(float)
    tot = d.groupby("run", observed=True)[["loss_gha", col]].sum()
    tot = tot[tot["loss_gha"] > 0]
    rel = (tot[col] - tot["loss_gha"]).abs() / tot["loss_gha"]
    ev = y > 0                                  # same rows for every model; tiny predictions are floored
    top = np.argsort(-y)[: max(1, int(0.001 * len(y)))]
    return {"r2_daily": float(r2_score(y, p)),
            "r2_log10_on_runoff_days": float(r2_score(np.log10(y[ev]), np.log10(np.clip(p[ev], 1e-9, None)))),
            "r2_run_totals": float(r2_score(tot["loss_gha"], tot[col])),
            "median_abs_error_of_run_total_pct": float(100 * rel.median()),
            "total_loss_ratio_pred_over_true": float(p.sum() / y.sum()),
            "ratio_on_top_0p1pct_days": float(p[top].sum() / y[top].sum())}


def _best_f1_threshold(y, s) -> float:
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def _classification_scores(y, s) -> dict:
    prec, rec, _ = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1))
    return {"pr_auc": float(average_precision_score(y, s)), "best_f1": float(f1[i]),
            "precision_at_best_f1": float(prec[i]), "recall_at_best_f1": float(rec[i]),
            "precision_at_80pct_recall": float(prec[rec >= 0.8].max())}


# --------------------------------------------------------------------------- #
# Risk calendar (from trusted simulation results)
# --------------------------------------------------------------------------- #
RISK_RAIN_CLASSES = ([1, 5, 10, 20, 30, 50, 1000], ["1-5", "5-10", "10-20", "20-30", "30-50", "50+"])
# the last class has no end: rain days more than a year after spraying (sprayed in autumn, rain two springs later)
# are counted too. Until 8 Dec 2026 it ended at 366 days and those days were left out of the tables.
RISK_TIME_CLASSES = ([0, 7, 14, 28, 56, 112, np.inf],
                     ["week 1", "week 2", "weeks 3-4", "weeks 5-8", "weeks 9-16", "after 16 weeks"])


def risk_calendar(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """When is pesticide loss likely? Uses only rows with trusted pesticide results."""
    month = pd.DatetimeIndex(clean["date"]).month
    g = clean.groupby(month)
    run_years = clean.groupby([clean["run"], pd.DatetimeIndex(clean["date"]).year], observed=True).ngroups
    by_month = pd.DataFrame({
        "rain_days": g.size(),
        "high_loss_days": g["high_loss"].sum(),
        "high_loss_chance_pct_of_rain_days": 100 * g["high_loss"].mean(),
        "runoff_chance_pct_of_rain_days": 100 * g["runoff_mm"].apply(lambda s: (s > 0).mean()),
        "mean_loss_gha_per_rain_day": g["loss_gha"].mean(),
        "share_of_all_loss_pct": 100 * g["loss_gha"].sum() / clean["loss_gha"].sum(),
    }).round(4)
    by_month.index.name = "month"
    by_month.attrs["run_years"] = run_years

    rain_cls = pd.cut(clean["rain_mm"], RISK_RAIN_CLASSES[0], right=False, labels=RISK_RAIN_CLASSES[1])
    weeks = pd.cut(clean["days_since_app"], RISK_TIME_CLASSES[0], right=False, labels=RISK_TIME_CLASSES[1])
    grid = clean.groupby([weeks, rain_cls], observed=False)["high_loss"].agg(["mean", "size"])
    table = (100 * grid["mean"]).where(grid["size"] >= 200).unstack().round(2)
    table.index.name, table.columns.name = "since_spraying", "rain_today_mm"
    return {"by_month": by_month, "by_rain_and_weeks": table}


RISK_FILES = {"by_rain_and_time": "risk_by_rain_and_time_share_of_dose.csv", "by_month": "risk_by_month_share_of_dose.csv"}


def risk_by_share_of_dose(clean: pd.DataFrame, limits_pct=SHARE_OF_DOSE_LIMITS_PCT) -> dict[str, pd.DataFrame]:
    """The risk calendar with a high-loss day defined as a share of the dose (PRZM's own results).

    How often is a rain day a high-loss day? Counted for each limit in `limits_pct`, for all
    sprayings together and for each spray season, in two ways:

        by_rain_and_time  rain on the day (mm) x time since the last spraying
        by_month          month of the year

    clean: rain-day rows with trusted pesticide results. Long tables with the columns limit_pct,
    sprayed, the class columns, rain_days, high_loss_days and chance_pct (100 x high-loss days /
    rain days; the app hides cells with few rain days).
    """
    loss, rate = clean["loss_gha"].to_numpy(dtype=float), _rate(clean)
    season = np.asarray(spray_window(clean["app_doy"])).astype(str) if "app_doy" in clean.columns else np.full(len(clean), "all")
    base = pd.DataFrame({
        "since_spraying": pd.cut(clean["days_since_app"].to_numpy(dtype=float), RISK_TIME_CLASSES[0], right=False,
                                 labels=RISK_TIME_CLASSES[1]),
        "rain_today_mm": pd.cut(clean["rain_mm"].to_numpy(dtype=float), RISK_RAIN_CLASSES[0], right=False,
                                labels=RISK_RAIN_CLASSES[1]),
        "month": pd.DatetimeIndex(clean["date"]).month.to_numpy(),
    })
    groups = [("all", np.ones(len(clean), dtype=bool))] + [(w, season == w) for w in sorted(set(season) - {"all", "other"})]
    out = {"by_rain_and_time": [], "by_month": []}
    for pct in limits_pct:
        high = pd.Series(is_high_loss(loss, rate, pct), name="high")
        for name, rows in groups:
            for key, by in (("by_rain_and_time", ["since_spraying", "rain_today_mm"]), ("by_month", ["month"])):
                g = high[rows].groupby([base.loc[rows, c] for c in by], observed=False).agg(["size", "sum"])
                t = g.rename(columns={"size": "rain_days", "sum": "high_loss_days"}).reset_index()
                t["chance_pct"] = (100.0 * t["high_loss_days"] / t["rain_days"].where(t["rain_days"] > 0)).round(3)
                t.insert(0, "sprayed", name)
                t.insert(0, "limit_pct", float(pct))
                out[key].append(t)
    return {k: pd.concat(v, ignore_index=True).astype({"rain_days": int, "high_loss_days": int}) for k, v in out.items()}


def write_risk_tables(features_path: str | Path, results: str | Path) -> dict[str, pd.DataFrame]:
    """Compute `risk_by_share_of_dose` from a feature table and write the two files to `results`. Trains nothing."""
    import pyarrow.parquet as pq

    have = set(pq.read_schema(features_path).names)
    cols = [c for c in ("date", "rain_mm", "days_since_app", "loss_gha", "app_rate_kgha", "app_doy", "pest_clean") if c in have]
    t = pq.read_table(features_path, columns=cols).to_pandas()
    tables = risk_by_share_of_dose(t[t["pest_clean"]])
    results = Path(results); results.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        table.to_csv(results / RISK_FILES[key], index=False)
    return tables


# --------------------------------------------------------------------------- #
# Loading (for the what-if tool)
# --------------------------------------------------------------------------- #
def load_models(model_dir: str | Path = "models") -> dict:
    model_dir = Path(model_dir)
    missing = [f for f in [*MODEL_FILES.values(), "meta.json"] if not (model_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{model_dir}: missing {missing}. Run `python -m runoffwatch train` first.")
    out = {name: _read_booster(model_dir / f) for name, f in MODEL_FILES.items()}
    out["meta"] = json.loads((model_dir / "meta.json").read_text())
    return out


def _read_booster(path: Path) -> lgb.Booster:
    """Read a saved model, also when git on Windows gave the file Windows line ends.

    LightGBM finds each tree in the file by counting bytes. Git on Windows can turn every line end
    into two bytes on checkout; then the counts are off and loading stops with "Model format error,
    expect a tree here". So the line ends are put back before the model is read.
    """
    return lgb.Booster(model_str=Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8"))


# --------------------------------------------------------------------------- #
# Frozen models and the check on runs that came later
# --------------------------------------------------------------------------- #
FROZEN_FILE = "models/FROZEN.json"


def fingerprint(model_dir: str | Path) -> dict[str, str]:
    """SHA-256 of every model file and of meta.json in a model folder.

    Windows line ends are removed first (git on Windows may add them on checkout), so the same
    models give the same fingerprint on every computer.
    """
    return {f: _sha256(Path(model_dir) / f) for f in [*MODEL_FILES.values(), "meta.json"]}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_frozen(model_dirs, manifest: str | Path = FROZEN_FILE, *, frozen_on: str, reason: str) -> dict:
    """Write down the fingerprints of the models in `model_dirs` (paths as seen from the repository root).

    From then on `train` refuses to overwrite these folders, and `check` only scores models that
    still match. To train new models on purpose: use another folder, or take the folder out of the file.
    """
    data = {"what": "Fingerprints of the saved models. A test on runs that arrived after this date is only "
                    "honest if the models were not changed in between.",
            "frozen_on": frozen_on, "reason": reason,
            "folders": {Path(d).as_posix(): fingerprint(d) for d in model_dirs}}
    Path(manifest).write_text(json.dumps(data, indent=2) + "\n")
    return data


def frozen_state(model_dir: str | Path, manifest: str | Path = FROZEN_FILE) -> dict | None:
    """Is this model folder frozen, and do its files still match?

    None: no fingerprint file, or the folder is not in it. Otherwise {"frozen_on", "changed"}, with
    `changed` listing the files that differ from the fingerprint or are missing (empty = unchanged).
    Every model file (MODEL_FILES and meta.json) is checked, also when the folder's entry leaves it out:
    a file without a fingerprint counts as changed, so an empty or partial entry never passes.
    The folders in the file are read from the repository root, which is the folder above the file's folder.
    """
    manifest = Path(manifest)
    try:
        data = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return None
    root, here = manifest.resolve().parent.parent, Path(model_dir).resolve()
    for folder, files in (data.get("folders") or {}).items():
        if (root / folder).resolve() == here:
            files = files if isinstance(files, dict) else {}

            def same(name: str) -> bool:
                if not isinstance(files.get(name), str):      # no fingerprint written down: cannot be shown unchanged
                    return False
                try:
                    return _sha256(here / name) == files[name]
                except OSError:                       # a missing file is a change too
                    return False
            names = {*MODEL_FILES.values(), "meta.json", *files}   # every model file, not only those in the entry
            return {"frozen_on": data.get("frozen_on"), "changed": sorted(f for f in names if not same(f))}
    return None


def score_new_runs(features_path: str | Path, model_dir: str | Path = "models", results: str | Path = "docs/results/check",
                   compare_with: str | Path | None = None, what_is_new: str = "",
                   manifest: str | Path = FROZEN_FILE) -> dict:
    """Score the frozen models on runs they were not trained on. Nothing is trained here.

    features_path: feature table of the new runs only (made with `features`).
    Only frozen, unchanged models are scored (see write_frozen): the point of this test is that
    the models could not be adjusted after the new runs were seen.
    Writes `new_runs_check.json` and `new_runs_check_by_year.csv` to `results`, and the predictions
    next to the feature table. `compare_with`: the `cv_summary.json` of the same models, whose
    pooled scores are copied into the result as the scores that were expected.
    """
    from .quality import app_year

    state = frozen_state(model_dir, manifest)
    if state is None:
        raise RuntimeError(f"{model_dir} is not frozen ({manifest}). Only frozen models are checked on new runs.")
    if state["changed"]:
        raise RuntimeError(f"{model_dir} was changed after it was frozen on {state['frozen_on']}: {state['changed']}. "
                           "Restore the frozen files (git checkout) before checking new runs.")
    m = load_models(model_dir)
    meta = m["meta"]
    t = load_features(features_path)
    if not len(t):
        raise RuntimeError(f"{features_path} has no rows")
    t["runoff_pred"] = m["runoff"].predict(t[meta["runoff_features"]])
    tc = t[t["pest_clean"]].copy()
    if not len(tc):
        raise RuntimeError(f"{features_path} has no rain day with trusted pesticide results")
    tc["loss_pred"] = tc["runoff_pred"] * conc_per_mm(meta, m["conc"].predict(tc[meta["conc_features"]]), _rate(tc))
    tc["year"] = app_year(pd.DatetimeIndex(tc["date"]))
    t["year"] = app_year(pd.DatetimeIndex(t["date"]))

    def scores(a: pd.DataFrame, c: pd.DataFrame) -> dict:
        r2 = lambda y, p: float(r2_score(y, p)) if len(y) > 1 else None  # noqa: E731
        total = float(c["loss_gha"].sum())
        return {"rain_days": int(len(a)), "rain_days_with_trusted_pesticide": int(len(c)),
                "runoff_r2": r2(a["runoff_mm"], a["runoff_pred"]),
                "runoff_r2_curve_number": r2(a["runoff_mm"], a["cn_runoff_mm"]),
                "loss_r2": r2(c["loss_gha"], c["loss_pred"]),
                "loss_total_pred_over_true": float(c["loss_pred"].sum() / total) if total > 0 else None}

    trained = sorted(float(d) for d in dig_doses(meta))
    doses = sorted(float(d) for d in np.unique(np.round(_rate(tc), 3)))
    by_year = pd.DataFrame({int(y): scores(a, tc[tc["year"] == y]) for y, a in t.groupby("year")}).T.rename_axis("year")
    expected = None
    if compare_with is not None and Path(compare_with).is_file():
        cv = json.loads(Path(compare_with).read_text())
        expected = {"from": str(Path(compare_with).as_posix()), "held_out_years": cv.get("held_out_years"),
                    **{k: cv.get("pooled", {}).get(k) for k in ("runoff_r2", "runoff_r2_curve_number", "loss_r2",
                                                               "loss_total_pred_over_true")},
                    "alarm_by_share_of_dose": {k: {x: v.get(x) for x in ("high_loss_days", "alarms", "precision", "recall")}
                                               for k, v in (cv.get("alarm_by_share_of_dose") or {}).items()}}
    out = {
        "what_is_new": what_is_new,
        "models": {"folder": Path(model_dir).as_posix(), "frozen_on": state["frozen_on"], "fingerprint": fingerprint(model_dir),
                   "trained_doses_kgha": trained},
        "runs": int(t["run"].nunique()), "fields": int(t["field"].nunique()) if "field" in t.columns else None,
        "doses_kgha": doses, "doses_not_in_training": [d for d in doses if not any(abs(d - x) < 1e-6 for x in trained)],
        "years": [int(y) for y in by_year.index],
        "pooled": scores(t, tc),
        "by_dose_kgha": {str(d): scores(t[np.isclose(_rate(t), d, atol=1e-3)], tc[np.isclose(_rate(tc), d, atol=1e-3)])
                         for d in doses},
        "by_spray_window": {str(w): scores(t[spray_window(t["app_doy"]) == w], c)
                            for w, c in tc.groupby(spray_window(tc["app_doy"]))},
        "alarm_by_share_of_dose": alarm_by_share_of_dose(tc),
        "expected_from_year_by_year_test": expected,
    }
    results = Path(results); results.mkdir(parents=True, exist_ok=True)
    fp = Path(features_path)
    tc[["year", "date", "run", "rain_mm", "runoff_mm", "runoff_pred", "cn_runoff_mm", "loss_gha", "loss_pred", "app_doy",
        *[c for c in ("app_rate_kgha",) if c in tc.columns]]].to_parquet(
        fp.with_name(f"{fp.stem}_check_predictions.parquet"), index=False)
    by_year.round(4).to_csv(results / "new_runs_check_by_year.csv")
    (results / "new_runs_check.json").write_text(json.dumps(out, indent=2))
    return out


def dig_doses(meta: dict) -> list:
    """The doses a saved model set was trained on (the delivered dose if the meta file does not say)."""
    return (meta.get("trained_on") or {}).get("doses_kgha") or [DEFAULT_RATE_KGHA]
