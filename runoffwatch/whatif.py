"""
What-if tool: "given this weather, what happens if I spray on day X?"

Uses the trained surrogate (runoff model x concentration model). No PRZM run is needed.

LIMITS - the tool can only answer what the training simulations cover. What the loaded models
have seen is written in their meta.json under "trained_on" (spray days of the year, doses, the
range of every input); `check_inputs` and `weather_range_notes` compare each question with it:

* one pesticide (Flufenacet) and one crop (winter cereals). Other products or crops need new
  PRZM runs.
* spray days: only the days of the year in "spray_days_seen". The standard models in models/ were
  trained on runs sprayed on 1 March only; the varied models in models/varied/ (used by the app and,
  by default, by `python -m runoffwatch whatif`) also on days in late winter/spring and in autumn.
  A spray day more than ten days from every day seen gets a warning. With models that only know
  1 March, "days since spraying" and the calendar date always moved together in training, so
  moving the spray day is an extrapolation.
* doses: only the doses in "doses_kgha". Models that know one dose scale the result in proportion
  to the dose; a dose outside the trained range gets a warning (the app and the command line
  refuse it).
* soil settings and weather are checked one by one against "feature_ranges". Combinations that
  never occur together in the training runs are not detected.
* it reproduces PRZM, a model. It was not checked against field measurements.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .features import DEFAULT_RATE_KGHA, MIN_RAIN_MM, weather_features
from .models import DEFAULT_SHARE_OF_DOSE_PCT, conc_per_mm, is_high_loss, load_models
from .przm_inp import SOIL_FEATURES

# Median field of the training runs (close to the standard FOCUS R1 soil).
DEFAULT_SOIL = {
    "usle_k": 0.34, "usle_ls": 0.33, "slope_pct": 2.0, "cn_2": 81.0,
    "h1_bd": 1.40, "h1_fc": 0.27, "h1_wp": 0.117, "h1_oc": 1.0, "h1_kd": 3.775,
    "h1_sand": 39.0, "h1_clay": 21.0, "h3_bd": 1.35, "h3_oc": 0.4,
}
# The four curve-number sets in the training runs, keyed by the growing-season value (cn_2).
CN_SETS = {73: (73, 73, 79, 86), 77: (77, 77, 82, 88), 81: (81, 81, 86, 91), 84: (84, 84, 89, 94)}
KOC = 377.5                 # sorption of the pesticide per unit organic carbon: Kd = KOC * OC% / 100
# Mean pan evaporation per month (mm/day) in the project weather files; used when a forecast has none.
MONTHLY_EVAP_MM = [0.65, 1.02, 1.80, 2.72, 3.34, 4.10, 4.43, 3.71, 2.68, 1.53, 0.86, 0.61]


def soil_settings(**changes) -> dict:
    """DEFAULT_SOIL with changes. Setting h1_oc also sets h1_kd (they are tied through KOC)."""
    soil = {**DEFAULT_SOIL, **changes}
    unknown = set(soil) - set(SOIL_FEATURES)
    if unknown:
        raise ValueError(f"unknown soil settings: {sorted(unknown)}")
    if "h1_oc" in changes and "h1_kd" not in changes:
        soil["h1_kd"] = KOC * soil["h1_oc"] / 100
    if soil["cn_2"] not in CN_SETS:
        raise ValueError(f"cn_2 must be one of {sorted(CN_SETS)} (the curve numbers present in the training runs)")
    return soil


def prepare_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Check a daily weather table and fill in evaporation if it is missing."""
    w = weather.copy()
    if "date" in w.columns:
        w = w.set_index(pd.to_datetime(w["date"])).drop(columns="date")
    w.index = pd.to_datetime(w.index)
    w = w.sort_index()
    missing = {"rain_mm", "temp_c"} - set(w.columns)
    if missing:
        raise ValueError(f"weather table needs columns {sorted(missing)}")
    if (w.index[-1] - w.index[0]).days != len(w) - 1:
        raise ValueError("weather table must have exactly one row per day, without gaps")
    if w[["rain_mm", "temp_c"]].isna().any().any() or (w["rain_mm"] < 0).any():
        raise ValueError("rain_mm and temp_c must be filled in, and rain cannot be negative")
    if "pan_evap_mm" not in w.columns:
        w["pan_evap_mm"] = np.array(MONTHLY_EVAP_MM)[w.index.month - 1]
    return w


def check_inputs(weather: pd.DataFrame, soil: dict, spray_date: pd.Timestamp, meta: dict,
                 rate_kgha: float = DEFAULT_RATE_KGHA) -> list[str]:
    """Plain-language warnings about asking the model something it has not seen."""
    notes = []
    trained = meta["trained_on"]
    seen = np.asarray(trained.get("spray_days_seen", [60, 61]), dtype=float)     # day of the year; 1 March = 60 or 61
    doses = [float(d) for d in trained.get("doses_kgha", [DEFAULT_RATE_KGHA])]
    if len(seen) <= 2:                                   # models that only know spraying on 1 March
        if spray_date.month not in (2, 3, 4):
            notes.append("All training simulations sprayed on 1 March. A spray date outside February-April "
                         "is outside what the model has seen; treat the result as a guess.")
    elif np.abs(seen - spray_date.dayofyear).min() > 10:
        notes.append("No training simulation was sprayed within ten days of this day of the year; "
                     "treat the result as a guess.")
    if len(doses) == 1 and abs(rate_kgha - doses[0]) > 1e-9:
        notes.append(f"All training simulations used {doses[0]:g} kg/ha. The result for {rate_kgha:g} kg/ha "
                     "is scaled in proportion to the dose.")
    elif not min(doses) <= rate_kgha <= max(doses):
        notes.append(f"The dose {rate_kgha:g} kg/ha is outside the doses in the training runs "
                     f"({min(doses):g} to {max(doses):g} kg/ha).")
    if (spray_date - weather.index[0]).days < 30:
        notes.append("Less than 30 days of weather before the spray date: 'rain in the previous 30 days' "
                     "is incomplete, so soil wetness is underestimated.")
    ranges = trained["feature_ranges"]
    for k, v in soil.items():
        lo, hi = ranges[k]
        if not lo <= v <= hi:
            notes.append(f"{k} = {v} is outside the range in the training runs ({lo:.3g} to {hi:.3g}).")
    return notes


# Weather inputs of the models that a reader can picture: (plain words with {v} = value and {d} = day, unit,
# also check the low end?). Rain amounts are only checked at the top: the models never see a dry day.
WEATHER_CHECKS = {
    "rain_mm": ("rain of {v} on {d}", "mm", False),
    "rain_7d_mm": ("{v} of rain in the 7 days before {d}", "mm", False),
    "rain_30d_mm": ("{v} of rain in the 30 days before {d}", "mm", False),
    "temp_c": ("a mean temperature of {v} on {d}", "°C", True),
    "frozen_precip_30d_mm": ("{v} of rain or snow on frosty days in the 30 days before {d}", "mm", False),
}


def weather_range_notes(weather: pd.DataFrame, days, meta: dict) -> list[str]:
    """Notes about weather on `days` that lies outside what the models saw in training (`feature_ranges` in meta).

    Only rain days count (rain of MIN_RAIN_MM or more): the models are not asked about the others.
    One note per input and direction, for the most extreme day, e.g.
    'Rain of 150 mm on 12 Mar is outside what the models were trained on (up to 48 mm). Treat the answer as a guess.'
    The training range is the 0.1 to 99.9 percentile of each input (`feature_ranges`).
    """
    ranges = (meta.get("trained_on") or {}).get("feature_ranges") or {}
    w = prepare_weather(weather)
    days = pd.DatetimeIndex(pd.to_datetime(list(days))).intersection(w.index)
    if days.empty:
        return []
    f = weather_features(w, [], None).loc[days]
    f = f[f["rain_mm"] >= MIN_RAIN_MM]
    notes = []
    for col, (words, unit, low_too) in WEATHER_CHECKS.items():
        v = f[col].dropna() if col in f.columns else pd.Series(dtype=float)
        if col not in ranges or v.empty:
            continue
        lo, hi = (float(x) for x in ranges[col])
        outside = [d for d in (v.idxmax() if v.max() > hi else None, v.idxmin() if low_too and v.min() < lo else None)
                   if d is not None]
        fmt = (lambda x: f"{x:.0f} {unit}") if unit == "mm" else (lambda x: f"{x:.1f} {unit}")
        trained = f"{lo:.1f} to {fmt(hi)}" if low_too else f"up to {fmt(hi)}"
        for day in outside:
            text = words.format(v=fmt(v[day]), d=f"{day.day} {day:%b}")
            notes.append(f"{text[:1].upper()}{text[1:]} is outside what the models were trained on ({trained}). "
                         "Treat the answer as a guess.")
    return notes


def predict_days(weather: pd.DataFrame, spray_date, soil: dict | None = None, models: dict | None = None,
                 model_dir: str | Path = "models", rate_kgha: float = DEFAULT_RATE_KGHA,
                 high_loss_pct_of_dose: float = DEFAULT_SHARE_OF_DOSE_PCT) -> pd.DataFrame:
    """Predicted runoff and pesticide loss for every day from the spray date on.

    rate_kgha: the dose that is sprayed, in kg/ha.
    high_loss_pct_of_dose: a day counts as a high-loss day when it loses at least this many percent
             of the dose (0.1 % of 2.4 kg/ha is 2.4 g/ha). The limit in g/ha is in
             `.attrs["high_loss_limit_gha"]`.
    weather: daily table (index or column `date`; rain_mm, temp_c, optional pan_evap_mm) that
             includes the spray date, ideally starting 30+ days before it.
    Returns one row per day: rain_mm, runoff_mm, loss_gha, high_loss_day.
    Notes about inputs the models have not seen are in `.attrs["notes"]` and raised as warnings.
    """
    models = models or load_models(model_dir)
    meta = models["meta"]
    soil = soil_settings(**(soil or {}))
    w = prepare_weather(weather)
    spray_date = pd.Timestamp(spray_date)
    if spray_date not in w.index:
        raise ValueError(f"spray date {spray_date.date()} is not inside the weather table")
    if not (np.isfinite(rate_kgha) and rate_kgha > 0):
        raise ValueError("the dose must be a number above zero")
    if not (np.isfinite(high_loss_pct_of_dose) and high_loss_pct_of_dose > 0):
        raise ValueError("the high-loss limit must be a share of the dose above zero")
    notes = check_inputs(w, soil, spray_date, meta, rate_kgha)
    for note in notes:
        warnings.warn(note, stacklevel=2)

    f = weather_features(w, [spray_date], CN_SETS[int(soil["cn_2"])], rate_kgha)
    for k, v in soil.items():
        f[k] = v
    f = f.loc[spray_date:]
    rainy = f["rain_mm"] >= MIN_RAIN_MM          # the models were trained on rain days only

    out = pd.DataFrame({"rain_mm": f["rain_mm"], "days_since_spraying": f["days_since_app"].astype(int)}, index=f.index)
    out["runoff_mm"] = 0.0
    out["loss_gha"] = 0.0
    if rainy.any():
        fr = f[rainy]
        runoff = models["runoff"].predict(fr[meta["runoff_features"]])
        conc = conc_per_mm(meta, models["conc"].predict(fr[meta["conc_features"]]), rate_kgha)
        out.loc[rainy, "runoff_mm"] = runoff
        out.loc[rainy, "loss_gha"] = runoff * np.where(conc > meta["conc_floor"] * 1.01, conc, 0.0)
    limit_gha = 10.0 * high_loss_pct_of_dose * rate_kgha     # percent of a dose in kg/ha, expressed in g/ha
    out["high_loss_day"] = is_high_loss(out["loss_gha"].to_numpy(), rate_kgha, high_loss_pct_of_dose)
    out.attrs["notes"] = notes
    out.attrs["high_loss_limit_gha"] = limit_gha
    return out


def window_length(horizon_days: int) -> int:
    """Days a spray day is judged on: the spray day itself and the `horizon_days` days after it.

    The one place that says how long the window is; `compare_spray_days` and the check of its verdict
    against PRZM (spraycheck.py) both use it, so the two cannot drift apart.
    """
    return int(horizon_days) + 1


def compare_spray_days(weather: pd.DataFrame, candidates, horizon_days: int = 14, soil: dict | None = None,
                       models: dict | None = None, model_dir: str | Path = "models",
                       rate_kgha: float = DEFAULT_RATE_KGHA,
                       high_loss_pct_of_dose: float = DEFAULT_SHARE_OF_DOSE_PCT) -> pd.DataFrame:
    """For each candidate spray date: predicted pesticide loss on the spray day and the `horizon_days` after it.

    The window is the spray day plus `horizon_days` days (horizon_days + 1 days in all; `days_covered`
    counts them). Lower is better. `high_loss_days` counts the days that lose at least `high_loss_pct_of_dose`
    percent of the dose. Only candidates whose whole window lies inside the weather table are
    ranked; a shorter window would look better only because it adds up fewer days.
    Raises ValueError when `horizon_days` is below 1 or a candidate lies outside the weather table.
    `.attrs["notes"]` lists every warning about inputs outside what the models have seen, including weather
    in the windows that is outside the training range (`weather_range_notes`).
    """
    try:
        whole = float(horizon_days) == int(horizon_days)
    except (TypeError, ValueError, OverflowError):
        whole = False
    if not (whole and horizon_days >= 1):
        raise ValueError(f"the days after the spray day to add up must be a whole number of at least 1, not {horizon_days!r}")
    w = prepare_weather(weather)
    candidates = pd.to_datetime(list(candidates))
    inside = candidates[candidates.isin(w.index)]
    if inside.empty:
        raise ValueError(f"no candidate spray day lies inside the weather table ({w.index[0].date()} to "
                         f"{w.index[-1].date()})" + (f"; the candidates start on {candidates[0].date()}" if len(candidates) else ""))
    if len(inside) < len(candidates):
        raise ValueError(f"{len(candidates) - len(inside)} candidate spray day(s) lie outside the weather table "
                         f"({w.index[0].date()} to {w.index[-1].date()})")
    horizon_days = int(horizon_days)
    models = models or load_models(model_dir)
    rows, notes, window_days = [], [], set()
    for c in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            days = predict_days(w, c, soil, models, rate_kgha=rate_kgha, high_loss_pct_of_dose=high_loss_pct_of_dose)
        notes += [n for n in days.attrs["notes"] if n not in notes]
        days = days.iloc[:window_length(horizon_days)]          # the spray day and the horizon_days days after it
        window_days.update(days.index)
        worst = days["loss_gha"].idxmax()
        rows.append({
            "spray_date": c.date(),
            "days_covered": len(days),
            "rain_in_window_mm": round(float(days["rain_mm"].sum()), 1),
            "predicted_loss_gha": round(float(days["loss_gha"].sum()), 3),
            "loss_pct_of_dose": round(100 * float(days["loss_gha"].sum()) / (1000 * rate_kgha), 4),
            "high_loss_days": int(days["high_loss_day"].sum()),
            "worst_day": worst.date() if days["loss_gha"].max() > 0 else None,
            "worst_day_loss_gha": round(float(days["loss_gha"].max()), 3),
        })
    out = pd.DataFrame(rows)
    notes += [n for n in weather_range_notes(w, sorted(window_days), models["meta"]) if n not in notes]
    full = out["days_covered"] == window_length(horizon_days)
    out["rank"] = out.loc[full, "predicted_loss_gha"].rank(method="min").astype("Int64").reindex(out.index)
    if not full.all():
        notes.append(f"{int((~full).sum())} candidate day(s) have fewer than {horizon_days} days of weather after "
                     "them and are not ranked.")
    out.attrs["notes"] = notes
    return out


def example_weather(start: str = "2026-01-20", days: int = 75, seed: int = 3) -> pd.DataFrame:
    """Made-up late-winter weather with a wet spell, for demos and tests (not real data)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D")
    rain = np.where(rng.random(days) < 0.35, rng.gamma(1.2, 4.0, days), 0.0).round(1)
    if days >= 52:                           # a storm front in the middle of March
        rain[48:52] = [14.0, 32.0, 21.0, 6.0]
    temp = (4 + 6 * np.linspace(0, 1, days) + rng.normal(0, 2, days)).round(1)
    return pd.DataFrame({"rain_mm": rain, "temp_c": temp}, index=idx.rename("date"))
