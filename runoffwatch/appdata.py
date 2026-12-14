"""
Helpers for the Streamlit app (`app.py`): find the result files, read them safely, format numbers.

Everything here is plain Python (no Streamlit), so it can be unit-tested. The result files can be
missing, half-written or have other columns while a training job rewrites them: every reader then
returns None, and the app shows a short "not available yet" note instead of failing.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from .features import DEFAULT_RATE_KGHA
from .paths import DATASETS

CAUTION = ("These numbers copy the simulator PRZM with one crop (winter cereals) and a fixed crop "
           "calendar. They are not field measurements.")
# Why 0.1 % of the dose on one day is a notable day: FOCUS SWS final report (2001/2003), section 6.2.3, "in all
# cases tested the maximum amount of runoff predicted was less than 1% of applied".
FOCUS_LIMIT_NOTE = ("FOCUS reports runoff losses below 1 % of the applied dose in all its test cases; "
                    "0.1 % on one day marks a notable day.")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# The simulated years are labelled 1990-1999, but their weather is the real weather of 2006-2015 (docs/DATA_REPORT.md;
# the same number as longrun.YEAR_SHIFT).
YEAR_SHIFT = 16
YEAR_SHIFT_NOTE = ("The simulations label their years 1990-1999, but their weather is the real weather of 2006-2015: "
                   f"add {YEAR_SHIFT} to a simulated year to get the year of its weather.")
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


# --------------------------------------------------------------------------- #
# Where things are
# --------------------------------------------------------------------------- #
def model_set(root: str | Path = ".") -> dict:
    """The model set the app uses: the varied one if `models/varied/meta.json` exists, else the standard one.

    Returns paths (relative to `root`) and a short name: {"name", "models", "results", "figures"}.
    """
    root = Path(root)
    if (root / "models/varied/meta.json").exists():
        return {"name": "varied", "models": root / "models/varied", "results": root / "docs/results/varied",
                "figures": root / "docs/figures/varied"}
    return {"name": "standard", "models": root / "models", "results": root / "docs/results",
            "figures": root / "docs/figures"}


def mtime(path: str | Path) -> float | None:
    """Modification time of a file (part of the cache key, so a changed file is read again); None if missing."""
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def find_scenarios(results_dir: str | Path) -> list[Path]:
    """Folders with a 45-year run (`france_by_year.csv`): the results folder itself, then its sub-folders.

    Sub-folders that hold the results of another data set (e.g. `docs/results/varied` seen from
    `docs/results`) are not scenarios of this one and are left out.
    """
    results_dir = Path(results_dir)
    other_sets = {Path(d["results"]).resolve() for d in DATASETS.values()} - {results_dir.resolve()}
    out = [results_dir] if (results_dir / "france_by_year.csv").is_file() else []
    if results_dir.is_dir():
        for sub in sorted(p for p in results_dir.iterdir() if p.is_dir()):
            if sub.resolve() not in other_sets and (sub / "france_by_year.csv").is_file():
                out.append(sub)
    return out


# --------------------------------------------------------------------------- #
# Reading files safely
# --------------------------------------------------------------------------- #
def read_json(path: str | Path) -> dict | None:
    """A JSON file as a dict, or None if it is missing, half-written or not an object."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_csv(path: str | Path, required: tuple[str, ...] = (), numeric: tuple[str, ...] = ()) -> pd.DataFrame | None:
    """A CSV file, or None if it is missing, unreadable, empty or lacks a `required` column.

    Columns in `numeric` are turned into numbers (bad cells become NaN) and rows where any of them
    is NaN are dropped, so a half-written last line does no harm. Extra columns are kept.
    """
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    if df.empty or any(c not in df.columns for c in (*required, *numeric)):
        return None
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if numeric:
        df = df.dropna(subset=list(numeric))
    return None if df.empty else df.reset_index(drop=True)


def dig(data, *keys, default=None):
    """data[k1][k2]... or `default` when a key is missing or a level is not a dict."""
    for k in keys:
        if not isinstance(data, dict) or k not in data:
            return default
        data = data[k]
    return data


def number(x) -> float | None:
    """x as a finite float, or None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def fmt_gha(x, unit: bool = True) -> str:
    """g/ha with sensible decimals: 1234 -> '1,234', 12.3 -> '12.3', 1.234 -> '1.23', 0.0042 -> '0.004'."""
    x = number(x)
    if x is None:
        return "n/a"
    a = abs(x)
    if a >= 100:
        s = f"{x:,.0f}"
    elif a >= 10:
        s = f"{x:.1f}"
    elif a >= 0.1 or a == 0:
        s = f"{x:.2f}"
    elif a >= 0.001:
        s = f"{x:.3f}"
    else:
        s = "less than 0.001"
    return f"{s} g/ha" if unit else s


def fmt_pct(x, decimals: int = 1, share: bool = False) -> str:
    """A percentage with 0-1 decimals. With share=True, x is a share (0.92 -> '92%')."""
    x = number(x)
    if x is None:
        return "n/a"
    return f"{100 * x if share else x:.{decimals}f}%"


def fmt_loss(gha, pct_of_dose=None) -> str:
    """A loss for a sentence: '2.40 g/ha (0.1% of the dose)'; below 0.001 g/ha 'practically none (less than 0.001 g/ha)',
    as in the farmer tab, so a tiny loss never reads '0.00 g/ha' or '0% of the dose'."""
    x = number(gha)
    if x is None:
        return "n/a"
    if abs(x) < 0.001:
        return "practically none (less than 0.001 g/ha)"
    return fmt_gha(x) + (f" ({fmt_share(pct_of_dose)} of the dose)" if number(pct_of_dose) is not None else "")


def fmt_share(pct_of_dose) -> str:
    """A share of the dose that was rounded before (`loss_pct_of_dose` has 4 decimals): 0 -> 'less than 0.001%'."""
    x = number(pct_of_dose)
    return "less than 0.001%" if x == 0 else fmt_pct_small(x)


def ratio_text(ratio) -> str:
    """How two amounts compare, in words: 3.2 -> 'about 3 times more', 1.2 -> 'about the same', 0.4 -> 'about 2.5 times less'.

    From 1/1.5 to 1.5 the two count as about the same; below that the inverse is given as 'times less'."""
    r = number(ratio)
    if r is None or r < 0:
        return "n/a"
    if r == 0:
        return "none at all"
    if 1 / 1.5 < r < 1.5:
        return "about the same"
    times = lambda v: f"{v:.0f}" if v >= 3 else f"{v:.1f}".removesuffix(".0")  # noqa: E731
    return f"about {times(r)} times more" if r >= 1.5 else f"about {times(1 / r)} times less"


def fmt_pct_small(x) -> str:
    """A small percentage of the dose: one decimal from 0.1%, two significant digits down to 0.001%
    (0.078 -> '0.078%'), and 'less than 0.001%' below that."""
    x = number(x)
    if x is None:
        return "n/a"
    if x == 0:
        return "0%"
    if abs(x) >= 0.1:
        return f"{x:.1f}%"
    return f"{x:.2g}%" if abs(x) >= 0.001 else "less than 0.001%"


def sim_year_text(year, short: bool = False) -> str:
    """A simulated year with the year of its weather: 1991 -> 'simulated year 1991 (weather of 2007)'.

    short=True: '1991 (weather 2007)', for chart axes. Text that is not a year is returned unchanged."""
    y = number(year)
    if y is None or y != int(y):
        return str(year)
    y = int(y)
    return f"{y} (weather {y + YEAR_SHIFT})" if short else f"simulated year {y} (weather of {y + YEAR_SHIFT})"


def sim_years_text(years) -> str:
    """'the 9 simulated years 1991-1999 (weather of 2007-2015)' from a list of simulated years."""
    ys = sorted({int(y) for y in (number(x) for x in years) if y is not None})
    if not ys:
        return "no year"
    if len(ys) == 1:
        return f"the {sim_year_text(ys[0])}"
    return (f"the {len(ys)} simulated years {ys[0]}-{ys[-1]} "
            f"(weather of {ys[0] + YEAR_SHIFT}-{ys[-1] + YEAR_SHIFT})")


def fmt_int(x) -> str:
    """A count with thousands separators (1553593 -> '1,553,593'); 'n/a' if it is not a number."""
    x = number(x)
    return "n/a" if x is None else f"{x:,.0f}"


def limit_gha(pct_of_dose, dose_kgha) -> float:
    """A share of the dose (in percent) as an amount in g/ha: 0.1 % of 2.4 kg/ha -> 2.4 g/ha."""
    return 10.0 * float(pct_of_dose) * float(dose_kgha)


def limit_text(pct_of_dose, dose_kgha=None) -> str:
    """'0.1% of the dose', with a dose also the amount: '0.1% of the dose (2.40 g/ha)'."""
    text = f"{fmt_pct_small(pct_of_dose)} of the dose"
    return text if dose_kgha is None else f"{text} ({fmt_gha(limit_gha(pct_of_dose, dose_kgha))})"


def alarm_scores(cv: dict | None, pct_of_dose) -> dict | None:
    """The alarm scores for one share-of-dose limit from `cv_summary.json`, or None if they are not there."""
    entry = dig(cv, "alarm_by_share_of_dose", f"{float(pct_of_dose):g}")
    return entry if isinstance(entry, dict) else None


def flag_text(days_above_limit) -> str:
    """Bar label for a spray day: '' / '1 day above the limit' / '3 days above the limit'."""
    n = number(days_above_limit)
    if not n:
        return ""
    return f"{n:.0f} day{'s' if n > 1 else ''} above the limit"


def season_means(by_date: pd.DataFrame) -> dict:
    """Mean share of the dose lost per spray season from the half-month table.

    `by_date`: columns `sprayed` ('03 Mar 1-15') and `mean_pct_of_dose_lost`; with a column `seasons`
    (number of simulated seasons behind each row) the mean is weighted by it.
    Returns {season name: {"mean", "low", "high"}}, low and high being the lowest and highest half-month.
    """
    out = {}
    for name, g in by_date.groupby(by_date["sprayed"].map(season), sort=False):
        v = pd.to_numeric(g["mean_pct_of_dose_lost"], errors="coerce")
        w = pd.to_numeric(g["seasons"], errors="coerce") if "seasons" in g.columns else pd.Series(1.0, index=g.index)
        ok = v.notna() & w.notna() & (w > 0)
        if ok.any():
            out[name] = {"mean": float((v[ok] * w[ok]).sum() / w[ok].sum()), "low": float(v[ok].min()),
                         "high": float(v[ok].max())}
    return out


# --------------------------------------------------------------------------- #
# The farmer view: a status for every spray day and the answer in one sentence
# --------------------------------------------------------------------------- #
STATUSES = ["OK", "Caution", "Avoid", "No forecast", "Outside season"]
CAUTION_SHARE = 0.5           # "Caution": the worst day after spraying reaches this share of the high-loss limit
RAIN_DAY_MM = 5.0             # with this much rain on the spray day itself, the day is never offered for spraying
MAX_KEPT_AGE_DAYS = 2         # a kept weather table whose forecast started longer ago than this gives no answer
# The training fields lie in France; a rough box around it (latitude, longitude).
FRANCE_BOX = {"lat": (41.0, 51.5), "lon": (-5.5, 10.0)}


def real_today(timezone: str | None = None) -> pd.Timestamp:
    """Today's date (midnight, without a time zone), in `timezone` if it is given and known, else on this computer.

    The one place where the farmer view asks for the real date, so that tests can replace it."""
    try:
        now = pd.Timestamp.now(tz=timezone) if timezone else pd.Timestamp.now()
    except Exception:                               # an unknown time zone name
        now = pd.Timestamp.now()
    return now.tz_localize(None).normalize() if now.tzinfo is not None else now.normalize()


def place_notes(place: dict) -> list[str]:
    """Warnings about where the field is: outside France (by the country code of the place search, or, without
    one, by a box around France) the models are on ground they have not seen. Notes the place search attached
    ('latitude and longitude swapped?') come first."""
    notes = [str(n) for n in (place.get("notes") or [])]
    lat, lon = number(place.get("latitude")), number(place.get("longitude"))
    code = place.get("country_code")
    outside = (code is not None and str(code).upper() != "FR") or (
        lat is not None and lon is not None
        and not (FRANCE_BOX["lat"][0] <= lat <= FRANCE_BOX["lat"][1] and FRANCE_BOX["lon"][0] <= lon <= FRANCE_BOX["lon"][1]))
    if outside:
        notes.append("This place is outside France. The models were trained on French fields only, so the answer "
                     "here is a rough guess.")
    return notes


def in_spray_season(dates, meta: dict | None, tolerance_days: int = 10) -> list[bool]:
    """For each date: was a training run sprayed within `tolerance_days` of this day of the year?

    The models only know spraying in the windows of the training runs. A date far from them gets no
    answer in the farmer view. Models that only know 1 March count February to April (as `check_inputs`).
    """
    seen = dig(meta, "trained_on", "spray_days_seen") or [60, 61]
    seen = sorted(int(d) for d in seen)
    out = []
    for d in pd.to_datetime(list(dates)):
        if len(seen) <= 2:
            out.append(d.month in (2, 3, 4))
        else:
            out.append(min(abs(d.dayofyear - x) for x in seen) <= tolerance_days)
    return out


def next_season_day(day, meta: dict | None, max_days: int = 400) -> pd.Timestamp | None:
    """The first date from `day` on that `in_spray_season` accepts (with its margin); None if there is none."""
    days = pd.date_range(pd.Timestamp(day).normalize(), periods=max_days)
    ok = in_spray_season(days, meta)
    return next((d for d, o in zip(days, ok) if o), None)


def season_hint(start, earliest, latest_start, meta: dict | None, n_days: int = 9) -> str:
    """What to do when none of the `n_days` days from `start` lies in the spray season.

    Every first day from `earliest` to `latest_start` can be chosen, and each brings `n_days` days. If one of
    those days lies in the season, say which way to move the first day; otherwise say when the next season starts.
    """
    start, earliest, latest_start = (pd.Timestamp(x).normalize() for x in (start, earliest, latest_start))
    reach = pd.date_range(earliest, latest_start + pd.Timedelta(days=n_days - 1))
    inside = [d for d, ok in zip(reach, in_spray_season(reach, meta)) if ok]
    before = [d for d in inside if d < start]
    after = [d for d in inside if d >= start + pd.Timedelta(days=n_days)]
    if before:
        return f"To try the tool, open \"Settings\" and choose an earlier first day, for example {fmt_day(before[-1])}."
    if after:
        return (f"To try the tool, open \"Settings\" and choose a later first day, for example "
                f"{fmt_day(min(after[0], latest_start))}.")
    nxt = next_season_day(latest_start + pd.Timedelta(days=n_days), meta)
    return (f"The next spray season the models know starts on {fmt_day(nxt)}. Come back a few days before it."
            if nxt is not None else "None of the days the app can check lies in a spray season the models know.")


def rainy_spray_days(rain_on_day, table: pd.DataFrame | None = None) -> list[bool]:
    """For each spray day: does it rain RAIN_DAY_MM or more on that day itself? (All False without rain values.)"""
    if rain_on_day is None:
        return [False] * (0 if table is None else len(table))
    return [number(r) is not None and number(r) >= RAIN_DAY_MM for r in rain_on_day]


def day_statuses(table: pd.DataFrame, limit_gha: float, in_season=None, rain_on_day=None) -> list[str]:
    """One of STATUSES for every row of `compare_spray_days`.

    Outside season: the models do not know spraying at this time of year.
    No forecast:    the weather table ends before the days after this spray day do.
    Avoid:          at least one day after spraying reaches the high-loss limit, or it rains
                    RAIN_DAY_MM or more on the spray day itself (`rain_on_day`: mm per spray day).
    Caution:        no such day, but the worst day reaches half the limit.
    OK:             everything else.

    Why the rain rule: nobody sprays into rain, but the simulator does not know that. It even loses
    less per mm of runoff on the spray day than on the days after (see the 1991 analysis), so by the
    numbers alone a day with heavy rain can look like the best day to spray.
    """
    in_season = [True] * len(table) if in_season is None else list(in_season)
    rainy = rainy_spray_days(rain_on_day, table)
    out = []
    for row, ok, wet in zip(table.itertuples(index=False), in_season, rainy):
        if not ok:
            out.append("Outside season")
        elif pd.isna(row.rank):
            out.append("No forecast")
        elif row.high_loss_days >= 1 or wet:
            out.append("Avoid")
        elif row.worst_day_loss_gha >= CAUTION_SHARE * limit_gha:
            out.append("Caution")
        else:
            out.append("OK")
    return out


def window_text(horizon: int) -> str:
    """The days the loss is added up over: 'the spray day and the 7 days after it'."""
    return f"the spray day and the {horizon} day{'s' if horizon != 1 else ''} after it"


def farmer_answer(table: pd.DataFrame, statuses, horizon: int, today=None, rain_on_day=None) -> dict:
    """The farmer view's answer: {"kind": "ok" | "wait" | "caution" | "avoid" | "none", "text": two or three sentences}.

    The loss of a spray day is added up over the spray day and the `horizon` days after it (`compare_spray_days`).
    Among the OK days the earliest is named first, because a forecast for the next days is more
    reliable than one for next week; the day with the lowest predicted loss is added if it is another.
    "wait": there is an OK day, but it is not the first day checked; the answer says why the earlier days are
    not good (rain on the spray day, outside the season, a day near or above the high-loss limit).
    `today`: if given, that day is called "today" and the next one "tomorrow".
    `rain_on_day`: rain in mm on each spray day; a day with RAIN_DAY_MM or more is never named as a day to spray.
    """
    t = table.assign(status=list(statuses), rainy=rainy_spray_days(rain_on_day, table)).sort_values("spray_date")
    today = None if today is None else pd.Timestamp(today).date()
    window = window_text(horizon)

    def name(d) -> str:
        day = pd.Timestamp(d).date()
        if today is not None and day == today:
            return f"today ({fmt_day(d)})"
        if today is not None and (day - today).days == 1:
            return f"tomorrow ({fmt_day(d)})"
        return fmt_day(d)

    def on(d) -> str:                      # "today (...)", "tomorrow (...)" or "on Thu 3 Dec 2026"
        text = name(d)
        return text if text.startswith(("today", "tomorrow")) else f"on {text}"

    def short(d) -> str:                   # "today", "tomorrow" or "Thu 3 Dec"
        day = pd.Timestamp(d)
        if today is not None and day.date() == today:
            return "today"
        if today is not None and (day.date() - today).days == 1:
            return "tomorrow"
        return f"{day:%a} {day.day} {day:%b}"

    def days_text(ds) -> str:              # "today", "Fri 6 Mar and Sat 7 Mar", "Fri 30 Jan to Wed 4 Feb"
        ds = sorted(pd.Timestamp(d) for d in ds)
        if len(ds) > 2 and all((b - a).days == 1 for a, b in zip(ds, ds[1:])):
            return f"{short(ds[0])} to {short(ds[-1])}"
        names = [short(d) for d in ds]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def loss(row) -> str:
        return fmt_loss(row.predicted_loss_gha, row.loss_pct_of_dose)    # never "0.00 g/ha": the table is rounded

    def why_not_earlier(earlier: pd.DataFrame) -> str:
        reasons = []
        wet = earlier[earlier["rainy"]]
        if len(wet):
            reasons.append(f"it rains {RAIN_DAY_MM:g} mm or more on the spray day ({days_text(wet['spray_date'])})")
        out = earlier[earlier["status"] == "Outside season"]
        if len(out):
            reasons.append(f"outside the spray season the models know ({days_text(out['spray_date'])})")
        near = earlier[earlier["status"].isin(["Avoid", "Caution"]) & ~(earlier["rainy"] & (earlier["status"] == "Avoid")
                                                                         & (earlier["high_loss_days"] < 1))]
        if len(near):
            reasons.append(f"a day near or above the high-loss limit follows ({days_text(near['spray_date'])})")
        nof = earlier[earlier["status"] == "No forecast"]
        if len(nof):
            reasons.append(f"the forecast is too short ({days_text(nof['spray_date'])})")
        if not reasons:
            return ""
        return " Not earlier: " + "; ".join(reasons) + "."

    ok, caution, avoid = (t[t["status"] == s] for s in ("OK", "Caution", "Avoid"))
    n = int(t["status"].isin(["OK", "Caution", "Avoid"]).sum())
    if len(ok):
        first, best = ok.iloc[0], ok.sort_values(["predicted_loss_gha", "spray_date"]).iloc[0]
        if first.spray_date == t.iloc[0].spray_date:
            kind = "ok"
            text = (f"**You can spray {on(first.spray_date)}.** On {window} the expected loss is "
                    f"{loss(first)}, and no day reaches the high-loss limit.")
        else:
            kind = "wait"
            text = (f"**Wait: the first good day is {name(first.spray_date)}.**"
                    f"{why_not_earlier(t[t['spray_date'] < first.spray_date])} If you spray {on(first.spray_date)}, "
                    f"the expected loss on {window} is {loss(first)}.")
        if best.spray_date != first.spray_date and best.predicted_loss_gha < first.predicted_loss_gha:
            text += f" The lowest loss is expected if you spray {on(best.spray_date)}: {loss(best)}."
        return {"kind": kind, "text": text}
    if len(caution):
        best = caution.sort_values(["predicted_loss_gha", "spray_date"]).iloc[0]
        return {"kind": "caution", "text": (
            f"**No clearly safe day among the {n} days checked.** The least risky is to spray {on(best.spray_date)}: "
            f"expected loss {loss(best)} on {window}. One day comes close to the high-loss limit.")}
    if len(avoid):
        wet = int(avoid["rainy"].sum())
        why = (f"For each of the {n} days checked, a high-loss day comes on {window}"
               + (f", or it rains {RAIN_DAY_MM:g} mm or more on the day itself ({wet} of them)." if wet else "."))
        dry = avoid[~avoid["rainy"]].sort_values(["predicted_loss_gha", "spray_date"])
        if dry.empty:
            return {"kind": "avoid", "text": f"**Wait.** {why} No day can be named as the least bad."}
        best = dry.iloc[0]
        return {"kind": "avoid", "text": (
            f"**Wait if you can.** {why} "
            f"The least bad is to spray {on(best.spray_date)}: expected loss {loss(best)}.")}
    return {"kind": "none", "text": "**No answer.** The forecast is too short for the days after spraying, "
                                    "or the days lie outside the spray season the models know."}


# --------------------------------------------------------------------------- #
# Risk calendar
# --------------------------------------------------------------------------- #
RISK_RAIN = ["1-5", "5-10", "10-20", "20-30", "30-50", "50+"]                           # rain on the day, mm
RISK_TIME = ["week 1", "week 2", "weeks 3-4", "weeks 5-8", "weeks 9-16", "after 16 weeks"]   # since the last spraying
# Tables written by `calendar` before 8 Dec 2026 call the last row "later", and it ends 366 days after spraying:
# rain days more than a year after spraying are not in them. The app shows such a row as RISK_OLD_LAST_ROW.
RISK_OLD_LAST = "later"
RISK_OLD_LAST_ROW = "weeks 17-52"
RISK_MIN_DAYS = 200           # a chance from fewer rain days than this is not shown


def sprayed_options(table: pd.DataFrame) -> dict[str, str]:
    """Names for the spray-season choice -> value in the column `sprayed`: all sprayings first, then spring, autumn."""
    have = [str(v) for v in dict.fromkeys(table["sprayed"])]
    order = sorted(have, key=lambda v: (v != "all", not v.startswith("spring"), v))
    return {"All sprayings" if v == "all" else v[:1].upper() + v[1:]: v for v in order}


def risk_grid(table: pd.DataFrame, limit_pct, sprayed: str = "all", min_days: int = RISK_MIN_DAYS) -> pd.DataFrame:
    """The risk calendar for one limit and one spray season: one row per (time since spraying, rain class).

    Columns: time, rain (labels for the chart), rain_days, high_loss_days, chance (percent; NaN when
    the cell has fewer than `min_days` rain days) and label ('78%', or 'too few'). Empty if nothing matches.
    `.attrs["ends_after_a_year"]` is True when the table is an old one whose last row stops 366 days after
    spraying (rain days later than that are not counted in it); see RISK_OLD_LAST.
    """
    t = table[(table["limit_pct"].astype(float).round(6) == round(float(limit_pct), 6)) & (table["sprayed"] == sprayed)]
    old = bool((t["since_spraying"] == RISK_OLD_LAST).any())
    t = t.assign(since_spraying=t["since_spraying"].replace({RISK_OLD_LAST: RISK_TIME[-1]}))
    t = t[t["since_spraying"].isin(RISK_TIME) & t["rain_today_mm"].isin(RISK_RAIN)].copy()
    if t.empty:
        return pd.DataFrame(columns=["time", "rain", "rain_days", "high_loss_days", "chance", "label"])
    t["chance"] = (100.0 * t["high_loss_days"] / t["rain_days"]).where(t["rain_days"] >= min_days)
    t["label"] = [f"{c:.0f}%" if c == c else "too few" for c in t["chance"]]
    t["time"] = t["since_spraying"].map(lambda v: (RISK_OLD_LAST_ROW if old and v == RISK_TIME[-1] else v))
    t["time"] = t["time"].map(lambda v: v[:1].upper() + v[1:])
    t["rain"] = t["rain_today_mm"].map(lambda v: f"{v} mm")
    order = {v: i for i, v in enumerate(RISK_TIME)}, {v: i for i, v in enumerate(RISK_RAIN)}
    t = t.sort_values(["since_spraying", "rain_today_mm"], key=lambda col: col.map(order[0] if col.name == "since_spraying" else order[1]))
    out = t[["time", "rain", "since_spraying", "rain_today_mm", "rain_days", "high_loss_days", "chance", "label"]].reset_index(drop=True)
    out.attrs["ends_after_a_year"] = old
    return out


def risk_chance(grid: pd.DataFrame, time: str, rain: str) -> float | None:
    """The chance (percent) in one cell of `risk_grid`, or None if the cell is missing or has too few days."""
    cell = grid[(grid["since_spraying"] == time) & (grid["rain_today_mm"] == rain)]
    return number(cell["chance"].iloc[0]) if len(cell) else None


def rule_of_thumb(grid: pd.DataFrame, weeks=("week 1", "week 2"), level: float = 50.0) -> int | None:
    """The smallest rain amount (mm) from which a rain day in the first two weeks is more likely than not a
    high-loss day: the lower end of the first rain class whose chance reaches `level` in all `weeks`."""
    for rain in RISK_RAIN:
        chances = [risk_chance(grid, w, rain) for w in weeks]
        if all(c is not None and c >= level for c in chances):
            return int(rain.split("-")[0].rstrip("+"))
    return None


def rank_labels(ranks) -> list[str]:
    """Ranks as text, ties marked: [1, 1, 3, NA] -> ['1 (tie)', '1 (tie)', '3', 'not ranked']."""
    ranks = pd.Series(ranks)
    counts = ranks.dropna().value_counts()
    return ["not ranked" if pd.isna(r) else f"{int(r)} (tie)" if counts[r] > 1 else f"{int(r)}" for r in ranks]


def axis_floor(lowest, step: float = 0.05) -> float:
    """Lower end for a 0-1 score axis: the lowest value rounded down to `step`, at least 0."""
    lowest = number(lowest)
    if lowest is None:
        return 0.0
    return max(0.0, round(math.floor(round(lowest / step, 6)) * step, 10))


def fmt_r2(x) -> str:
    x = number(x)
    return "n/a" if x is None else f"{x:.2f}"


def fmt_day(d) -> str:
    """A date as 'Tue 3 Mar 2026'."""
    t = pd.Timestamp(d)
    return f"{t:%a} {t.day} {t:%b %Y}"


def spraying_text(spraying: dict | None) -> str:
    """`{"day": 1, "month": 3, "rate_kgha": 2.4}` -> 'sprayed on 1 March with 2.4 kg/ha (2,400 g/ha)'."""
    day, month, rate = (number(dig(spraying, k)) for k in ("day", "month", "rate_kgha"))
    if day is None or month is None or not 1 <= month <= 12:
        return "spraying not stated"
    text = f"sprayed on {day:.0f} {MONTH_NAMES[int(month) - 1]}"
    return text + (f" with {rate:g} kg/ha ({1000 * rate:,.0f} g/ha)" if rate is not None else "")


def scenario_label(folder: Path, summary: dict | None, results_dir: Path) -> str:
    """Name of a 45-year scenario for the selector, from its `france_summary.json`."""
    spraying = dig(summary, "spraying")
    base = "Standard run" if Path(folder) == Path(results_dir) else f"Scenario '{Path(folder).name}'"
    return f"{base}: {spraying_text(spraying)}" if spraying else base


def scenario_short(summary: dict | None, folder: Path) -> str:
    """Short name of a 45-year scenario: 'Spraying on 1 March', or the folder name if the date is not stated."""
    day, month = (number(dig(summary, "spraying", k)) for k in ("day", "month"))
    if day is None or month is None or not 1 <= month <= 12:
        return f"Scenario '{Path(folder).name}'"
    return f"Spraying on {day:.0f} {MONTH_NAMES[int(month) - 1]}"


# --------------------------------------------------------------------------- #
# Spray windows and the advisor text
# --------------------------------------------------------------------------- #
def spray_windows(days) -> str:
    """Spray days of the year as date ranges, e.g. '15 Feb-30 Apr and 1 Oct-30 Nov'.

    The same date is one day later in a leap year (after February), so a range starts with the
    date of a common year and ends with the date of a leap year.
    """
    days = sorted(int(d) for d in days)
    if not days:
        return "no spray days"
    groups, start = [], days[0]
    for a, b in zip(days, days[1:] + [None]):
        if b is None or b - a > 3:
            groups.append((start, a))
            start = b

    def text(d, year):
        t = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=d - 1)
        return f"{t.day} {t:%b}"

    return " and ".join(text(a, 2001) if text(a, 2001) == text(b, 2000) else f"{text(a, 2001)}-{text(b, 2000)}"
                        for a, b in groups)


def trained_doses(meta: dict | None) -> list[float]:
    """The doses (kg/ha) the loaded models have seen, lowest first; the standard dose if the meta does not say."""
    on = dig(meta, "trained_on", default={}) or {}
    raw = on.get("doses_kgha") if isinstance(on, dict) else None
    doses = sorted({d for d in (number(x) for x in (raw if isinstance(raw, (list, tuple)) else [])) if d and d > 0})
    return doses or [DEFAULT_RATE_KGHA]


def default_dose(doses: list[float]) -> float:
    """The dose the app starts with: the standard dose if the models have seen that range, else their highest dose."""
    return DEFAULT_RATE_KGHA if doses[0] <= DEFAULT_RATE_KGHA <= doses[-1] else doses[-1]


def spray_limits(meta: dict) -> str:
    """The 'Limits' lines about spray day and dose, true for the models that were loaded.

    The app's dose box only takes doses inside the trained range, so only the spray day can still
    be outside what the models have seen.
    """
    on = dig(meta, "trained_on", default={}) or {}
    days = on.get("spray_days_seen") or [60, 61]
    doses = [1000 * d for d in trained_doses(meta)]
    if len(days) <= 2:                               # models that only know the delivered runs
        text = (f"- These models only know **spraying on {spray_windows(days)}**. Another spray day is a guess.\n"
                "- In those runs \"days since spraying\" and the calendar date move together, so the model "
                "cannot tell them apart. Moving the spray day is new to it.\n")
    else:
        text = (f"- These models learned from runs sprayed **{spray_windows(days)}**. A spray day outside these "
                "windows is still a guess.\n")
    if len(doses) == 1:
        return text + f"- These models only know one dose, **{doses[0]:,.0f} g/ha**, so the dose is fixed.\n"
    return text + (f"- These models learned from doses of **{doses[0]:,.0f} to {doses[-1]:,.0f} g/ha**. "
                   "A dose outside this range cannot be entered.\n")


def headline(ranked: pd.DataFrame, horizon: int) -> str:
    """The advisor's result in one sentence. `ranked`: ranked rows of `compare_spray_days`."""
    r = ranked.sort_values("predicted_loss_gha")
    best, worst = r.iloc[0], r.iloc[-1]
    ties = int((r["predicted_loss_gha"] == best.predicted_loss_gha).sum()) - 1
    also = f" (and {ties} other day{'s' if ties > 1 else ''} with the same loss)" if ties else ""
    text = (f"Lowest predicted loss: spraying on **{fmt_day(best.spray_date)}**{also}: "
            f"**{fmt_loss(best.predicted_loss_gha)}** on {window_text(horizon)}.")
    if len(r) > 1:
        text += f" Highest: spraying on **{fmt_day(worst.spray_date)}**: **{fmt_loss(worst.predicted_loss_gha)}**."
    return text


def weather_template(weather: pd.DataFrame) -> str:
    """CSV text in the upload format (date, rain_mm, temp_c, pan_evap_mm) from a daily weather table."""
    w = weather.copy()
    w.index = pd.to_datetime(w.index).strftime("%Y-%m-%d")
    cols = [c for c in ("rain_mm", "temp_c", "pan_evap_mm") if c in w.columns]
    return w[cols].rename_axis("date").reset_index().to_csv(index=False)


def half_month(label: str) -> str:
    """'03 Mar 1-15' -> 'Mar 1-15', '02 Feb 16-end' -> 'Feb 16-end' (the leading number only sorts)."""
    parts = str(label).split(" ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isdigit() else str(label)


def first_year(text: str) -> int:
    """The first four-digit year in a text ('before (1979-2005)' -> 1979), or 9999 if there is none."""
    m = re.search(r"(1[89]|20)\d\d", str(text))
    return int(m.group(0)) if m else 9999


def season(label: str) -> str:
    """'03 Mar 1-15' -> 'Spring (Feb-Apr)', '10 Oct 1-15' -> 'Autumn (Oct-Nov)'."""
    head = str(label).split(" ", 1)[0]
    if head.isdigit():
        return "Autumn (Oct-Nov)" if int(head) >= 8 else "Spring (Feb-Apr)"
    return "Other"


# --------------------------------------------------------------------------- #
# How often is the spray-day answer wrong? (spray_verdict_check.json, made by `spraycheck`)
# --------------------------------------------------------------------------- #
SPRAY_CHECK_FILE = Path("docs/results/varied/spray_verdict_check.json")    # the held-out-year result


def spray_check_entry(check: dict | None, horizon: int = 7, limit_pct: float = 0.1) -> dict | None:
    """The result for the app's own rule (with the 5 mm rule) at this window and limit, else at 7 days and 0.1 %.

    None unless the file is the held-out-year check (only then were the years new to the copy) and the copy
    said OK at least once."""
    if dig(check, "file_kind") != "held_out_years":
        return None
    entries = [h for h in (dig(check, "headline") or []) if isinstance(h, dict) and h.get("rule_5mm") == "with"]

    def find(n, pct):
        return next((h for h in entries if h.get("horizon_days") == n and number(h.get("limit_pct")) is not None
                     and abs(number(h["limit_pct"]) - float(pct)) < 1e-9), None)

    h = find(int(horizon), limit_pct) or find(7, 0.1)
    copy = dig(h, "methods", "copy")
    if not isinstance(copy, dict) or not number(copy.get("said_ok")) or number(copy.get("dangerous")) is None:
        return None
    return h


def spray_check_caption(check: dict | None, horizon: int = 7, limit_pct: float = 0.1) -> str | None:
    """One sentence for the farmer tab: how often PRZM had a high-loss day after the copy said OK (None: no result)."""
    h = spray_check_entry(check, horizon, limit_pct)
    if h is None:
        return None
    c = h["methods"]["copy"]
    return (f"Checked against PRZM on {int(h['events']):,} past sprayings in years the copy had never seen, with the "
            f"weather that really fell: when the copy said OK ({h['horizon_days']} days after spraying, "
            f"{fmt_pct_small(h['limit_pct'])} of the dose), PRZM had a high-loss day after "
            f"{fmt_int(c['dangerous'])} ({fmt_pct(c.get('dangerous_share_of_ok'), 1, share=True)}) of them. "
            "Errors of the weather forecast are not part of this check.")


def spray_check_about(check: dict | None, horizon: int = 7, limit_pct: float = 0.1) -> str | None:
    """The About tab's line: the caption plus how a rule that looks at rain only did on the same sprayings."""
    text = spray_check_caption(check, horizon, limit_pct)
    if text is None:
        return None
    h = spray_check_entry(check, horizon, limit_pct)
    better, near = h.get("rain_rules_as_good_or_better") or [], h.get("rain_rules_nearly_as_good") or []
    c = h["methods"]["copy"]
    words = {"rain_total_fitted": "\"avoid if more than a set amount of rain falls in these days\" (the amount "
                                  "chosen on the other years)",
             "rain_day_20mm": "\"avoid if any of these days has 20 mm of rain or more\""}
    parts = []
    for m, rule in words.items():
        r = dig(h, "methods", m)
        if not isinstance(r, dict):
            continue
        how = "as good as the copy or better" if m in better else ("nearly as good as the copy" if m in near
                                                                    else "not as good as the copy")
        parts.append(f"The rain-only rule {rule} was {how}: it said OK for {fmt_pct(r.get('ok_share'), 0, share=True)} "
                     f"of the sprayings (the copy: {fmt_pct(c.get('ok_share'), 0, share=True)}), and PRZM had a "
                     f"high-loss day after {fmt_pct(r.get('dangerous_share_of_ok'), 1, share=True)} of them.")
    return " ".join([text, *parts])
