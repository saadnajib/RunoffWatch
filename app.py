"""
RunoffWatch - interface to the whole project (Streamlit).

Start from the repository root with:

    streamlit run app.py

Seven tabs, each answering one question: should I spray and on which day (the farmer view, which
gets the weather and the forecast itself from the public Open-Meteo service), which spray day loses
least with my own weather table (the advisor), how much rain after spraying is dangerous (the risk
calendar), is the copy of PRZM right, spring or autumn spraying, 45 years of French weather, and
about/limits. Each tab starts with the answer; the detail is in fold-out boxes. A "high-loss day"
is a day that loses at least a chosen share of the dose (not a fixed amount in g/ha). The app reads
the models in `models/` and the result files in `docs/results/` (and `docs/figures/`) at run time; a
missing or half-written result file shows a short "not available yet" note. The simulation data
itself is not needed. Only the first tab needs the internet. The numbers come from a machine-learning
copy (surrogate) of the PRZM model, not from field measurements.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from runoffwatch import appdata as ad
from runoffwatch import weather as wx
from runoffwatch.models import DEFAULT_SHARE_OF_DOSE_PCT, MODEL_FILES, SHARE_OF_DOSE_LIMITS_PCT
from runoffwatch.whatif import (CN_SETS, compare_spray_days, example_weather, load_models, predict_days,
                                prepare_weather, soil_settings, window_length)

st.set_page_config(page_title="RunoffWatch", layout="wide")
SET = ad.model_set()
EXAMPLE_FIRST_DAY = "2026-03-06"     # with the example weather: candidates before, during and after a storm
NOT_YET = "Not available yet: {what} is missing or being rewritten. Reload the page later."
TAB_FARMER, TAB_ADVISOR, TAB_RISK, TAB_QUALITY, TAB_SEASON, TAB_FRANCE, TAB_ABOUT = TABS = [
    "Should I spray?", "Pick a spray day", "Risk calendar", "Is the copy right?", "Spring or autumn?",
    "45 years of weather", "About"]
# the same high-loss limit, shown in four tabs
LIMIT_KEYS = ("limit_advisor", "limit_risk", "limit_quality", "limit_farmer")
# The farmer view asks in plain words; these are the model inputs behind the answers.
FARMER_SOILS = ["soaks in fast", "soaks in", "soaks in slowly", "stands or runs off"]     # lowest to highest curve number
# The slope is not asked: the models hardly respond to it (the field keeps the typical slope of DEFAULT_SOIL).
FARMER_PLACE = "Orléans"          # where the page starts: a cereal region inside the area of the training runs
FARMER_DAYS = 9                   # spray days compared, starting with the start day
# Every weather table that was fetched is kept here, to have something to show when the service is down.
WEATHER_STORE = Path(os.environ.get("RUNOFFWATCH_WEATHER_STORE", "data/weather_store"))


# --------------------------------------------------------------------------- #
# Cached reading (the file's modification time is part of the key)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _csv(path: str, stamp, required: tuple, numeric: tuple):
    return ad.read_csv(path, required, numeric)


@st.cache_data(show_spinner=False)
def _json(path: str, stamp):
    return ad.read_json(path)


def csv(path, required=(), numeric=()):
    return _csv(str(path), ad.mtime(path), tuple(required), tuple(numeric))


def jsn(path):
    return _json(str(path), ad.mtime(path))


@st.cache_resource(show_spinner="Loading the models ...")
def _models(model_dir: str, stamp):
    return load_models(model_dir)


def get_models():
    """(models, None) or (None, error text)."""
    d = SET["models"]
    try:
        return _models(str(d), tuple(ad.mtime(d / f) for f in [*MODEL_FILES.values(), "meta.json"])), None
    except Exception as e:  # missing or half-written model file
        return None, f"The models in `{d}` could not be loaded ({e})."


def colors() -> dict:
    """Chart colours, stepped for the light or the dark theme (validated categorical slots 1-4)."""
    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = False
    if dark:
        return {"cat": ["#338ced", "#e76624", "#00a888", "#d28e05"], "muted": "#6b6b6b",
                "seq": ["#0f4a96", "#cce3fd"], "line": "#e6e6e6", "ink_high": "#1a1a1a", "ink_low": "#e6e6e6"}
    return {"cat": ["#257de0", "#f47230", "#00b894", "#f2a600"], "muted": "#b4b4b4",
            "seq": ["#cce3fd", "#0e3d7e"], "line": "#333333", "ink_high": "#ffffff", "ink_low": "#333333"}


def show(chart):
    st.altair_chart(chart, width="stretch")


def intro(question: str, how: str, task: str):
    """Top of a tab: the question it answers, how to read it, and the project task it belongs to."""
    st.markdown(f"#### {question}")
    st.caption(f"{how} Project task: {task}.")


def _copy_limit(src: str):
    for key in LIMIT_KEYS:
        if key != src:
            st.session_state[key] = st.session_state[src]


def limit_picker(key: str, label: str) -> float:
    """The high-loss limit as a share of the dose. Four tabs show it; changing one changes the others."""
    if st.session_state.get(key) not in SHARE_OF_DOSE_LIMITS_PCT:
        others = [st.session_state.get(k) for k in LIMIT_KEYS if k != key]
        st.session_state[key] = next((v for v in others if v in SHARE_OF_DOSE_LIMITS_PCT), DEFAULT_SHARE_OF_DOSE_PCT)
    return st.select_slider(label, options=list(SHARE_OF_DOSE_LIMITS_PCT), key=key, format_func=ad.fmt_pct_small,
                            on_change=_copy_limit, args=(key,))


# --------------------------------------------------------------------------- #
# Tab 1: should I spray? (the farmer view: it gets the weather itself)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _places(name: str):
    return wx.find_place(name)


def _store_file(latitude: float, longitude: float) -> Path:
    return WEATHER_STORE / f"{latitude:.2f}_{longitude:.2f}.json"


@st.cache_data(ttl=3600, show_spinner="Getting the weather ...")
def _weather_live(latitude: float, longitude: float):
    table = wx.fetch_daily(latitude, longitude)
    fetched = pd.Timestamp.now(tz="UTC")
    try:
        wx.save_table(table, _store_file(latitude, longitude), fetched)
    except OSError:                  # a folder that cannot be written is no reason to show no answer
        pass
    info = dict(table.attrs)
    table.attrs = {}                 # the cache cannot store them with the table; they travel beside it
    return table, info, fetched


def _weather(latitude: float, longitude: float):
    """(table, info, time fetched, problem). Live if the service answers; otherwise the table kept from the last
    time it did, with the service's problem as text. With neither, the WeatherError goes on to the caller."""
    try:
        return (*_weather_live(latitude, longitude), None)
    except wx.WeatherError as e:
        kept = wx.load_table(_store_file(latitude, longitude))
        if kept is None:
            raise
        table, fetched = kept
        info = dict(table.attrs)
        table.attrs = {}
        return table, info, fetched, str(e)


def status_strip(days: pd.DataFrame):
    """One box per spray day, coloured and labelled with its status."""
    c = colors()
    fill = {"OK": "#0aac23", "Caution": "#fbb315", "Avoid": "#dc3c3d", "No forecast": c["muted"],
            "Outside season": c["muted"]}
    ink = {"OK": "#1a1a1a", "Caution": "#1a1a1a", "Avoid": "#ffffff"}
    df = days.assign(ink=days["status"].map(lambda s: ink.get(s, c["line"])))
    kinds = [k for k in ad.STATUSES if k in set(df["status"])]
    x = alt.X("day:N", sort=list(df["day"]), title=None, scale=alt.Scale(paddingInner=0.08),
              axis=alt.Axis(labelAngle=0, orient="top", domain=False, ticks=False, labelLimit=120))
    tips = [alt.Tooltip("day:N", title="Spray day"), alt.Tooltip("status:N", title="Status"),
            alt.Tooltip("loss:N", title="Expected loss"), alt.Tooltip("flagged:Q", title="High-loss days counted"),
            alt.Tooltip("rain_today:Q", title="Rain on the spray day (mm)", format=".1f"),
            alt.Tooltip("rain:Q", title="Rain in all days counted (mm)", format=".0f")]
    boxes = alt.Chart(df).mark_rect(cornerRadius=6).encode(
        x=x, color=alt.Color("status:N", title=None, scale=alt.Scale(domain=kinds, range=[fill[k] for k in kinds]),
                             legend=alt.Legend(orient="bottom")), tooltip=tips)
    words = alt.Chart(df).mark_text(fontSize=14, fontWeight=600).encode(
        x=x, text="status:N", color=alt.Color("ink:N", scale=None, legend=None), tooltip=tips)
    return (boxes + words).properties(height=140)


def rain_chart(weather: pd.DataFrame, start, today, last, first=None, days_before: int = 14):
    """Rain from two weeks before the first day checked to the last day that counts for the answer.

    Past days are not rain-gauge measurements: they are what the weather service's model holds for
    those days. The chart says "Past days", not "Measured". `first`: the real date when the table is an old,
    kept one; its forecast days before that date are labelled "Old forecast"."""
    c = colors()
    today = pd.Timestamp(today)
    first = today if first is None else pd.Timestamp(first)
    w = weather.loc[pd.Timestamp(start) - pd.Timedelta(days=days_before):pd.Timestamp(last)]
    w = w.rename_axis("date").reset_index()
    w["kind"] = ["Past days" if d < today else "Old forecast" if d < first else "Forecast" for d in w["date"]]
    w["day"] = [f"{d.day} {d:%b}" for d in w["date"]]            # one band per day: each bar stands over its own date
    order = list(w["day"])
    kinds = [k for k in ("Past days", "Old forecast", "Forecast") if k in set(w["kind"])]
    shade = {"Past days": c["muted"], "Old forecast": c["cat"][3], "Forecast": c["cat"][0]}
    bars = alt.Chart(w, height=190).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("day:O", sort=order, title=None, scale=alt.Scale(paddingInner=0.3),
                axis=alt.Axis(labelAngle=0, labelOverlap="greedy")),
        y=alt.Y("rain_mm:Q", title="Rain (mm per day)"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=kinds, range=[shade[k] for k in kinds]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("date:T", title="Day", format="%a %d %b"), alt.Tooltip("kind:N", title="Rain is"),
                 alt.Tooltip("rain_mm:Q", title="Rain (mm)", format=".1f"),
                 alt.Tooltip("temp_c:Q", title="Mean temperature (°C)", format=".1f")])
    first = pd.Timestamp(start)
    mark = alt.Chart(pd.DataFrame({"day": [f"{first.day} {first:%b}"]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=1.5, color=c["line"]).encode(x=alt.X("day:O", sort=order, bandPosition=0))
    return bars + mark


def tab_farmer(models, error):
    intro("Should I spray, and on which day?",
          "Say where the field is. The app gets the weather of the last weeks and the forecast itself, "
          "and checks each of the next days.", "4, the spray-day advisor")
    if models is None:
        st.error(error)
        return
    meta = models["meta"]
    a, b, d = st.columns([3, 3, 2], gap="medium")
    with a:
        text = st.text_input("Where is the field?", value=FARMER_PLACE, key="farmer_place",
                             help="A town, or latitude and longitude, for example 47.90, 1.90")
    with b:
        soil_word = st.selectbox("After rain, water on the field", FARMER_SOILS, index=2, key="farmer_soil")
    with d:
        dose = dose_box(meta, key="dose_farmer", compact=True)

    use_own = f" You can still use the tab \"{TAB_ADVISOR}\" with your own weather table."
    try:
        places = _places(text.strip())
    except wx.WeatherError as e:
        st.error(f"{e}{use_own}")
        return
    if not places:
        st.warning("No place with this name was found. Check the spelling, or type latitude and longitude, "
                   "for example 47.90, 1.90.")
        return
    place = places[0]
    if len(places) > 1:                  # several towns of that name: the choice sits under the name, not in a row of its own
        labels = wx.distinct_labels(places)          # two towns can have the same name and region
        with a:                                       # chosen by position, so equal labels cannot mix them up
            i = st.selectbox("Which place?", range(len(places)), format_func=lambda i: labels[i],
                             key=f"farmer_which_{text.strip()}")
        place = {**places[i], "label": labels[i]}
    for note in ad.place_notes(place):  # outside France; latitude and longitude swapped?
        st.warning(note)
    try:
        weather, info, fetched, problem = _weather(round(place["latitude"], 2), round(place["longitude"], 2))
    except wx.WeatherError as e:
        st.error(f"{e}{use_own}")
        return
    today, last = pd.Timestamp(info["today"]), weather.index[-1]          # today: the first forecast day of the table
    now = ad.real_today(info.get("timezone"))
    age = (now - today).days                                               # a kept table can be days old
    if problem and age > ad.MAX_KEPT_AGE_DAYS:
        st.error(f"**The forecast is too old.** {problem} The last weather kept for this place was fetched on "
                 f"{fetched:%d %b %Y}; its forecast started on {ad.fmt_day(today)}, {age} days ago. No spray answer "
                 f"is given from such an old forecast. Try again later.{use_own}")
        return
    # With a kept table, the days of its forecast before the real date are past: they are never offered for spraying.
    first = now if problem and age > 0 else today
    fresh = first.date() >= (now - pd.Timedelta(days=1)).date()

    result = st.container()              # the answer comes first on the page; the settings it depends on sit below it
    with st.expander("Settings"):
        e1, e2, e3 = st.columns(3, gap="large")
        with e1:
            earliest = (weather.index[0] + pd.Timedelta(days=30)).date()
            start = pd.Timestamp(st.date_input("First day to check", value=first.date(), min_value=earliest,
                                               max_value=first.date(), key="farmer_start",
                                               help="Today, or an earlier day to see what would have happened."))
        with e2:
            horizon = st.slider("Days after the spray day to add up", 3, 7, 7, key="farmer_horizon",
                                help="The loss is added up over the spray day and this many days after it.")
        with e3:
            limit = limit_picker(LIMIT_KEYS[3], "A high-loss day loses at least this share of the dose")
    limit_gha = ad.limit_gha(limit, dose)

    numbers = sorted(CN_SETS)
    soil = soil_settings(cn_2=float(numbers[min(FARMER_SOILS.index(soil_word), len(numbers) - 1)]))
    candidates = [day for day in pd.date_range(start, periods=FARMER_DAYS)
                  if day in weather.index and not today <= day < first]        # not the past days of an old forecast
    season = ad.in_spray_season(candidates, meta)
    if not any(season):
        result.error("**No answer for this time of year.** The models only know spraying in certain weeks:\n"
                     + ad.spray_limits(meta).split("\n")[0].lstrip("- ")
                     + "\n\n" + ad.season_hint(start, earliest, first, meta, FARMER_DAYS))
        return
    table = compare_spray_days(weather, candidates, horizon, soil, models, rate_kgha=dose, high_loss_pct_of_dose=limit)
    rain_on_day = [float(weather.loc[pd.Timestamp(x), "rain_mm"]) for x in table["spray_date"]]
    statuses = ad.day_statuses(table, limit_gha, season, rain_on_day)
    answer = ad.farmer_answer(table, statuses, horizon, today=first if start == first and fresh else None,
                              rain_on_day=rain_on_day)
    days = pd.DataFrame({
        "day": [f"{pd.Timestamp(x):%a} {pd.Timestamp(x).day} {pd.Timestamp(x):%b}" for x in table["spray_date"]],
        "status": statuses,
        "loss": [ad.fmt_loss(g, p) if s in ("OK", "Caution", "Avoid") else "no answer"
                 for g, p, s in zip(table["predicted_loss_gha"], table["loss_pct_of_dose"], statuses)],
        "flagged": table["high_loss_days"], "rain": table["rain_in_window_mm"], "rain_today": rain_on_day})

    with result:
        if problem:
            st.warning(f"{problem} Shown instead: the weather kept from the last successful request, "
                       f"{fetched:%d %b %Y %H:%M} UTC. Its forecast starts on {ad.fmt_day(today)} and may be out of date."
                       + (f" Its days before {ad.fmt_day(first)} are past, so the days checked start on "
                          f"{ad.fmt_day(first)}." if first > today else ""))
        dry = info.get("days_without_rain") or []
        if dry:
            st.warning(f"The weather service has no rain value for {len(dry)} of the past days "
                       f"({ad.fmt_day(dry[0])} to {ad.fmt_day(dry[-1])}). They count as dry here, so the soil may be "
                       "wetter than the app assumes.")
        if start < first:
            st.info(f"Looking back from {ad.fmt_day(start)}: up to {ad.fmt_day(today - pd.Timedelta(days=1))} the "
                    "app uses the weather service's record of past days, not a forecast. So this shows what would "
                    "have happened."
                    + (f" The days from {ad.fmt_day(today)} to {ad.fmt_day(first - pd.Timedelta(days=1))} come from "
                       "an old forecast and are not checked as spray days." if first > today else ""))
        {"ok": st.success, "wait": st.warning, "caution": st.warning, "avoid": st.error,
         "none": st.error}[answer["kind"]](answer["text"])
        st.markdown("##### Day by day: if I spray on this day")
        show(status_strip(days))
        st.caption(f"OK: no day from the spray day to {horizon} days after it loses {ad.limit_text(limit, dose)} or more. "
                   "Caution: one day reaches half of that. Avoid: at least one day reaches it, or it rains "
                   f"{ad.RAIN_DAY_MM:g} mm or more on the spray day itself. "
                   "No forecast: the forecast ends before those days do.")
        checked = ad.spray_check_caption(jsn(ad.SPRAY_CHECK_FILE), horizon, limit)
        if checked:
            st.caption(checked)
        st.markdown("##### Rain at the field")
        last_counted = pd.Timestamp(table["spray_date"].iloc[-1]) + pd.Timedelta(days=horizon)
        show(rain_chart(weather, start, today, last_counted, first))
        old_shown = first > today and last_counted >= today
        st.caption("The dashed line is the first day checked. Grey: past days, as the weather service's model has "
                   "them (not rain-gauge measurements)."
                   + (f" Yellow: old forecast, days that the kept forecast of {fetched:%d %b} predicted and that are "
                      "now past." if old_shown else "")
                   + (" Blue: forecast. A rain forecast beyond about five days is weak, so look again every day."
                      if last_counted >= first else ""))
        for note in table.attrs["notes"]:
            st.warning(note)

    with st.expander("The numbers behind each day"):
        view = pd.DataFrame({"Spray day": [ad.fmt_day(x) for x in table["spray_date"]], "Status": statuses,
                             "Expected loss (g/ha)": table["predicted_loss_gha"],
                             "Share of the dose": table["loss_pct_of_dose"].map(ad.fmt_share),
                             "Rain on the spray day (mm)": rain_on_day,
                             "Rain in all days counted (mm)": table["rain_in_window_mm"],
                             "High-loss days counted": table["high_loss_days"],
                             "Worst day": [ad.fmt_day(x) if x else "none" for x in table["worst_day"]]})
        st.dataframe(view, hide_index=True, column_config={
            "Expected loss (g/ha)": st.column_config.NumberColumn(format="%.3f"),
            "Rain on the spray day (mm)": st.column_config.NumberColumn(format="%.1f"),
            "Rain in all days counted (mm)": st.column_config.NumberColumn(format="%.1f")})
    cell = (f"{info['grid_latitude']:.2f}, {info['grid_longitude']:.2f}"
            if ad.number(info.get("grid_latitude")) is not None and ad.number(info.get("grid_longitude")) is not None
            else "not stated")
    st.caption(f"Place: {place['label']} (weather cell {cell}). Weather from {ad.fmt_day(weather.index[0])} to "
               f"{ad.fmt_day(last)}, fetched {fetched:%d %b %Y %H:%M} UTC. {wx.SOURCE}. The place name and the "
               "coordinates, rounded to about 1 km, are sent to that service.")
    if last_counted < today:
        basis = "with the weather as the weather service has it for those days"
    elif problem:
        basis = f"with an old forecast kept from {fetched:%d %b %Y}"
    else:
        basis = "with the forecast as it stands"
    st.info(f"This is what the simulator PRZM would expect for Flufenacet on winter cereals, {basis}. "
            "It was not checked against field measurements and is not advice for a real spraying decision. "
            "The slope of the field is not asked: the models do not respond to slope. In PRZM the amount of runoff "
            "water comes from the curve number and does not depend on slope; slope only changes soil erosion.")


# --------------------------------------------------------------------------- #
# Tab 2: pick a spray day
# --------------------------------------------------------------------------- #
def step_weather():
    with st.container(border=True):
        st.markdown("##### Step 1 · Weather")
        source = st.radio("Weather source", ["Example weather (made up)", "Upload my own CSV"],
                          horizontal=True, label_visibility="collapsed")
        raw = example_weather()
        if source.startswith("Upload"):
            st.download_button("Download a template CSV", ad.weather_template(prepare_weather(example_weather())),
                               file_name="weather_template.csv", mime="text/csv")
            st.caption("Columns: `date, rain_mm, temp_c`, optional `pan_evap_mm`. One row per day: "
                       "about 30 days before the first spray day, then the forecast.")
            up = st.file_uploader("Daily weather CSV", type="csv")
            if up is None:
                st.info("Upload a file to continue, or switch to the example.")
                return None, False
            raw = pd.read_csv(up)
        try:
            weather = prepare_weather(raw)
        except Exception as e:  # tell the reader what is wrong with the file
            st.error(f"Could not use this weather file: {e}")
            return None, False
        rain = weather["rain_mm"].rename_axis("date").reset_index()
        show(alt.Chart(rain, height=120).mark_bar(color=colors()["cat"][0], cornerRadiusEnd=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("rain_mm:Q", title="Rain (mm/day)"),
            tooltip=[alt.Tooltip("date:T", title="Day"), alt.Tooltip("rain_mm:Q", title="Rain (mm)")]))
        st.caption(f"{len(weather)} days, {ad.fmt_day(weather.index[0])} to {ad.fmt_day(weather.index[-1])}; "
                   f"{weather['rain_mm'].sum():.0f} mm of rain in total.")
        return weather, source.startswith("Example")


def step_field() -> dict:
    with st.container(border=True):
        st.markdown("##### Step 2 · Field")
        slope = st.slider("Slope (%)", 0.0, 25.0, 2.0, 0.5)
        numbers = sorted(CN_SETS)
        ends = {numbers[0]: f"{numbers[0]} · soil soaks rain up", numbers[-1]: f"{numbers[-1]} · rain runs off"}
        cn = st.select_slider("How easily rain runs off (curve number)", options=numbers, value=81,
                              format_func=lambda v: ends.get(v, str(v)))
        with st.expander("More soil settings"):
            oc = st.slider("Organic carbon in topsoil (%)", 0.2, 5.0, 1.0, 0.1)
            sand = st.slider("Sand in topsoil (%)", 10, 89, 39)
            clay = st.slider("Clay in topsoil (%)", 5, 60, 21)
            st.caption("The other soil properties stay at a typical field of the training runs.")
    return soil_settings(slope_pct=slope, h1_oc=oc, h1_sand=float(sand), h1_clay=float(clay), cn_2=float(cn))


def dose_box(meta: dict, key: str = "dose_advisor", compact: bool = False) -> float:
    """The dose in kg/ha, limited to the doses the loaded models were trained on.

    compact: say the trained range in the help bubble instead of a line under the box."""
    doses = ad.trained_doses(meta)
    low, high = doses[0], doses[-1]
    if low == high:                      # one dose only: nothing to choose
        note = f"Fixed: the models were trained on one dose only ({low:g} kg/ha)."
        st.number_input("Dose (kg/ha)", value=low, disabled=True, format="%.2f", key=key, help=note if compact else None)
        if not compact:
            st.caption(note)
        return low
    note = f"The models were trained on doses from {low:g} to {high:g} kg/ha."
    dose = st.number_input("Dose (kg/ha)", min_value=low, max_value=high, value=ad.default_dose(doses), step=0.01,
                           format="%.2f", key=key, help=note if compact else None)
    if not compact:
        st.caption(note)
    return min(high, max(low, round(float(dose), 2)))


def step_spraying(weather, example: bool, meta: dict):
    with st.container(border=True):
        st.markdown("##### Step 3 · Spraying")
        if weather is None:
            st.caption("Choose the weather first.")
            return None
        dose = dose_box(meta)
        first_ok, last_ok = weather.index[min(30, len(weather) - 2)].date(), weather.index[-2].date()
        if example and pd.Timestamp(EXAMPLE_FIRST_DAY) in weather.index[:-1]:
            first_ok = pd.Timestamp(EXAMPLE_FIRST_DAY).date()     # days before and after the storm in March
        start = st.date_input("First day you could spray", value=first_ok, min_value=weather.index[0].date(),
                              max_value=last_ok)
        limit = limit_picker(LIMIT_KEYS[0], "Flag a day that loses at least this share of the dose")
        st.caption(f"You spray {1000 * dose:,.0f} g/ha, so a day is flagged from "
                   f"{ad.fmt_gha(ad.limit_gha(limit, dose))} lost in one day.")
        with st.expander("More options"):
            n = st.slider("Number of candidate days", 1, 14, 10)
            horizon = st.slider("Days after the spray day to add up", 3, 30, 14,
                                help="The loss is added up over the spray day and this many days after it.")
    candidates = [d for d in pd.date_range(start, periods=n) if d in weather.index[:-1]]
    return {"dose": dose, "candidates": candidates, "horizon": horizon, "limit": limit}


def loss_bar_chart(table: pd.DataFrame):
    """Predicted loss per candidate day as horizontal bars; the lowest day(s) and flagged days are labelled."""
    c = colors()
    df = table.copy()
    df["day"] = df["spray_date"].map(lambda d: f"{pd.Timestamp(d):%a} {pd.Timestamp(d).day} {pd.Timestamp(d):%b}")
    df["kind"] = ["Not ranked" if pd.isna(r) else "Lowest loss" if r == 1 else "Other days" for r in df["rank"]]
    flags = df["high_loss_days"].map(ad.flag_text)
    df["mark"] = ["  " + ", ".join(t for t in (("lowest" if k == "Lowest loss" else ""), f) if t)
                  for k, f in zip(df["kind"], flags)]
    df["rank_text"] = ad.rank_labels(df["rank"])
    kinds = [k for k in ["Lowest loss", "Other days", "Not ranked"] if k in set(df["kind"])]
    shades = {"Lowest loss": c["cat"][1], "Other days": c["cat"][0], "Not ranked": c["muted"]}
    y = alt.Y("day:N", sort=list(df["day"]), title="Spray day", axis=alt.Axis(labelLimit=200))
    top = float(df["predicted_loss_gha"].max())
    room = alt.Scale(domain=[0, 1.3 * top]) if top > 0 else alt.Scale()       # room for the labels at the bar ends
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=18).encode(
        y=y, x=alt.X("predicted_loss_gha:Q", title="Predicted loss (g/ha)", scale=room),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=kinds, range=[shades[k] for k in kinds]),
                        legend=alt.Legend(orient="top", labelLimit=300)),
        tooltip=[alt.Tooltip("day:N", title="Spray day"), alt.Tooltip("rank_text:N", title="Rank"),
                 alt.Tooltip("predicted_loss_gha:Q", title="Predicted loss (g/ha)", format=".3f"),
                 alt.Tooltip("rain_in_window_mm:Q", title="Rain in window (mm)", format=".1f"),
                 alt.Tooltip("high_loss_days:Q", title="Days above the limit")])
    text = alt.Chart(df).mark_text(align="left", dx=4, limit=220, color=c["line"]).encode(   # readable in both themes
        y=y, x="predicted_loss_gha:Q", text="mark:N")
    # Streamlit fits legend and axis inside the height, so they are added to 30 px per bar
    return (bars + text).properties(height=120 + 30 * len(df))


def day_by_day(weather, table, soil, models, plan, best_date):
    dose, horizon, limit = plan["dose"], plan["horizon"], plan["limit"]
    st.markdown("##### What happens after one spray day")
    options = list(table["spray_date"])
    pick = st.selectbox("Spray day to look at", options, index=options.index(best_date), format_func=ad.fmt_day)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        days = predict_days(weather, pd.Timestamp(pick), soil, models, rate_kgha=dose,
                            high_loss_pct_of_dose=limit).iloc[:window_length(horizon)]     # the spray day and the days after it
    days = days.rename_axis("date").reset_index()
    days["day"] = days["date"].map(lambda d: f"{d.day} {d:%b}")
    c = colors()
    limit_gha = ad.limit_gha(limit, dose)
    x = alt.X("day:N", sort=list(days["day"]), title=None, axis=alt.Axis(labelAngle=0, labelOverlap="greedy"))
    tips = [alt.Tooltip("date:T", title="Day", format="%a %d %b"), alt.Tooltip("rain_mm:Q", title="Rain (mm)"),
            alt.Tooltip("runoff_mm:Q", title="Runoff (mm)", format=".2f"),
            alt.Tooltip("loss_gha:Q", title="Loss (g/ha)", format=".3f")]
    st.markdown("**Rain (mm per day)**")
    show(alt.Chart(days, height=140).mark_bar(color=c["cat"][0], cornerRadiusEnd=3).encode(
        x=x, y=alt.Y("rain_mm:Q", title=None), tooltip=tips))
    st.markdown("**Predicted pesticide loss (g/ha per day)**")
    loss = alt.Chart(days, height=140).mark_bar(color=c["cat"][1], cornerRadiusEnd=3).encode(
        x=x, y=alt.Y("loss_gha:Q", title=None), tooltip=tips)
    near = days["loss_gha"].max() >= 0.25 * limit_gha        # else the line would squash the bars
    if near:
        rule = pd.DataFrame({"limit": [limit_gha], "label": [f"limit: {ad.fmt_gha(limit_gha)}"]})
        line = alt.Chart(rule).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=c["line"]).encode(y="limit:Q")
        label = alt.Chart(rule).mark_text(align="right", dx=-4, dy=-7, color=c["line"]).encode(
            y="limit:Q", x=alt.value("width"), text="label:N")
        loss = loss + line + label
    show(loss)
    flagged = int(days["high_loss_day"].sum())
    st.caption(f"Over these {len(days)} days: {days['rain_mm'].sum():.0f} mm of rain, "
               f"{days['runoff_mm'].sum():.1f} mm of it runs off, carrying {ad.fmt_gha(days['loss_gha'].sum())}. "
               + (f"{flagged} day{'s' if flagged != 1 else ''} reach{'es' if flagged == 1 else ''} the limit "
                  f"of {ad.limit_text(limit, dose)}." if near else
                  f"No day comes near the limit of {ad.limit_text(limit, dose)}.")
               + " Only rain days can lose pesticide.")


def show_result(weather, soil, plan, models):
    st.markdown("##### Result")
    if weather is None or plan is None:
        st.info("The result appears here once the weather is chosen.")
        return
    if not plan["candidates"]:
        st.warning("No candidate day lies inside the weather table.")
        return
    dose, horizon, limit = plan["dose"], plan["horizon"], plan["limit"]
    table = compare_spray_days(weather, plan["candidates"], horizon, soil, models, rate_kgha=dose,
                               high_loss_pct_of_dose=limit)
    for note in table.attrs["notes"]:
        st.warning(note)
    ranked = table[table["rank"].notna()].sort_values("predicted_loss_gha")
    if ranked.empty:
        st.warning("No candidate day has a full window of weather after it. "
                   "Add fewer days after spraying, or add forecast days.")
        return
    st.success(ad.headline(ranked, horizon))
    best = ranked.iloc[0]
    st.caption(f"g/ha = grams of pesticide washed off one hectare with runoff water. You spray "
               f"{1000 * dose:,.0f} g/ha, so the lowest result is {ad.fmt_share(best.loss_pct_of_dose)} of the dose.")
    show(loss_bar_chart(table))
    st.caption("A shorter bar is better. \"Days above the limit\": days that lose at least "
               f"{ad.limit_text(limit, dose)} in one day. Days with the same loss share a rank. "
               "Grey bars are not ranked: the weather table ends before their window does.")
    day_by_day(weather, table, soil, models, plan, best.spray_date)
    with st.expander("All numbers as a table"):
        view = table.assign(spray_date=table["spray_date"].map(ad.fmt_day), rank=ad.rank_labels(table["rank"]),
                            loss_pct_of_dose=table["loss_pct_of_dose"].map(ad.fmt_share),
                            worst_day=table["worst_day"].map(lambda d: ad.fmt_day(d) if d else "none"))
        st.dataframe(view, hide_index=True, column_order=[
            "rank", "spray_date", "predicted_loss_gha", "loss_pct_of_dose", "rain_in_window_mm", "high_loss_days",
            "worst_day", "worst_day_loss_gha", "days_covered"], column_config={
            "rank": "Rank (1 = best)",
            "spray_date": "Spray day",
            "predicted_loss_gha": st.column_config.NumberColumn("Predicted loss (g/ha)", format="%.3f"),
            "loss_pct_of_dose": "Loss (share of dose)",
            "rain_in_window_mm": st.column_config.NumberColumn("Rain (mm)", format="%.1f"),
            "high_loss_days": st.column_config.NumberColumn("Days above the limit"),
            "worst_day": "Worst day",
            "worst_day_loss_gha": st.column_config.NumberColumn("Loss on worst day (g/ha)", format="%.3f"),
            "days_covered": st.column_config.NumberColumn("Days covered")})
    st.info(ad.CAUTION)


def tab_advisor(models, error):
    intro("Which spray day loses the least pesticide?",
          "Go through the three steps on the left. The answer appears on the right and changes as you move a control.",
          "4, the spray-day advisor")
    if models is None:
        st.error(error)
        return
    left, right = st.columns([2, 3], gap="large")
    with left:
        weather, example = step_weather()
        soil = step_field()
        plan = step_spraying(weather, example, models["meta"])
    with right:
        show_result(weather, soil, plan, models)
    with st.expander("Limits: read before trusting a number"):
        st.markdown(
            "- The model learned from **PRZM simulations**, not from field measurements. It tells you what PRZM "
            "would say.\n"
            "- All simulations are for **one herbicide (Flufenacet) on winter cereals**. Other products and crops "
            "are **not covered**.\n" + ad.spray_limits(models["meta"]) +
            "- The app warns above the result when your spray day is outside what the models have seen.\n"
            "- The limit for a flagged day is a share of the dose that you choose. Which share is serious depends "
            "on the compound; no value here is an official limit.\n"
            "- \"Loss\" is pesticide leaving the field edge with runoff water. What reaches a stream is not modelled.\n"
            "- The sliders change one soil property at a time. Real soils change several together; unusual "
            "combinations are not covered by the training runs.\n"
            "- On years it has not seen, the model can miss extreme storms.\n"
            "- A weather forecast is uncertain; so is everything computed from it.")


# --------------------------------------------------------------------------- #
# Tab 2: risk calendar
# --------------------------------------------------------------------------- #
def risk_heatmap(grid: pd.DataFrame):
    """Chance that a rain day is a high-loss day: time since spraying (rows) by rain on the day (columns)."""
    c = colors()
    times, rains = list(dict.fromkeys(grid["time"])), list(dict.fromkeys(grid["rain"]))
    base = alt.Chart(grid).encode(
        x=alt.X("rain:N", sort=rains, title="Rain on the day", scale=alt.Scale(paddingInner=0.05),
                axis=alt.Axis(labelAngle=0, orient="top", domain=False, ticks=False)),
        y=alt.Y("time:N", sort=times, title="Time since spraying", scale=alt.Scale(paddingInner=0.08),
                axis=alt.Axis(domain=False, ticks=False)))
    tips = [alt.Tooltip("time:N", title="Since spraying"), alt.Tooltip("rain:N", title="Rain on the day"),
            alt.Tooltip("label:N", title="Chance of a high-loss day"),
            alt.Tooltip("rain_days:Q", title="Rain days counted", format=","),
            alt.Tooltip("high_loss_days:Q", title="High-loss days among them", format=",")]
    cells = base.mark_rect(cornerRadius=3).encode(
        color=alt.condition("isValid(datum.chance)",
                            alt.Color("chance:Q", title="Chance (%)", scale=alt.Scale(domain=[0, 100], range=c["seq"]),
                                      legend=alt.Legend(orient="right", gradientLength=200)),
                            alt.value(c["muted"])),
        tooltip=tips)
    text = base.mark_text(fontSize=14, fontWeight=600).encode(
        text="label:N", tooltip=tips,
        color=alt.condition("isValid(datum.chance) && datum.chance >= 50", alt.value(c["ink_high"]), alt.value(c["ink_low"])))
    return (cells + text).properties(height=90 + 46 * len(times))


def tab_risk():
    res = SET["results"]
    intro("How much rain after spraying is dangerous?",
          "These are PRZM's own results for all simulated fields and years, not predictions of the copy.",
          "2, high-loss days")
    table = csv(res / "risk_by_rain_and_time_share_of_dose.csv",
                required=("sprayed", "since_spraying", "rain_today_mm"), numeric=("limit_pct", "rain_days", "high_loss_days"))
    if table is None:
        st.info(NOT_YET.format(what="`risk_by_rain_and_time_share_of_dose.csv`"))
        return
    seasons = ad.sprayed_options(table)
    left, right = st.columns(2, gap="large")
    with left:
        limit = limit_picker(LIMIT_KEYS[1], "A high-loss day loses at least this share of the dose")
        st.caption(f"That is {ad.fmt_gha(ad.limit_gha(limit, 2.4))} in one day at a dose of 2.4 kg/ha.")
    with right:
        choice = st.radio("Field sprayed in", list(seasons), horizontal=True) if len(seasons) > 1 else next(iter(seasons))
    grid = ad.risk_grid(table, limit, seasons[choice])
    if grid.empty:
        st.info(NOT_YET.format(what=f"the risk table for a limit of {ad.fmt_pct_small(limit)}"))
        return

    pct = lambda v: "n/a" if v is None else f"{v:.0f}%"  # noqa: E731
    for col, rain in zip(st.columns(3), ("10-20", "20-30", "30-50")):
        card(col, f"Rain of {rain} mm in week 1", pct(ad.risk_chance(grid, "week 1", rain)),
             "Chance that such a rain day in the first week after spraying is a high-loss day.")
    mm = ad.rule_of_thumb(grid)
    st.markdown(f"**Rule of thumb:** in the first two weeks after spraying, a day with **{mm} mm of rain or more** is more "
                "likely than not a high-loss day. If that much rain is expected, wait." if mm is not None else
                "**Rule of thumb:** with this limit no rain class with enough rain days reaches a chance of 50% in both of "
                "the first two weeks.")

    st.markdown("##### Chance that a rain day is a high-loss day")
    show(risk_heatmap(grid))
    st.caption("Read it like a calendar: pick the row for the time since spraying and the column for the rain of the "
               "day. A darker cell means a higher chance." if colors()["ink_high"] == "#ffffff" else
               "Read it like a calendar: pick the row for the time since spraying and the column for the rain of the "
               "day. A lighter cell means a higher chance.")
    left_out = (" This table was made before 8 Dec 2026: its last row stops one year after spraying, and the rain days "
                "after that are not counted. Run `calendar` again to count them."
                if grid.attrs.get("ends_after_a_year") else "")
    st.caption(f"Counted: {int(grid['rain_days'].sum()):,} simulated rain days of single fields; sprayings: {choice}.{left_out} "
               f"A high-loss day loses at least {ad.fmt_pct_small(limit)} of the dose. Cells with fewer than "
               f"{ad.RISK_MIN_DAYS} rain days show \"too few\". Winter cereals and Flufenacet only.")

    months = csv(res / "risk_by_month_share_of_dose.csv", required=("sprayed", "month"),
                 numeric=("limit_pct", "month", "rain_days", "high_loss_days"))
    with st.expander("By month of the year"):
        if months is None:
            st.info(NOT_YET.format(what="`risk_by_month_share_of_dose.csv`"))
        else:
            m = months[(months["limit_pct"].round(6) == round(float(limit), 6)) & (months["sprayed"] != "all")
                       & (months["rain_days"] >= ad.RISK_MIN_DAYS)].copy()
            if seasons[choice] != "all":
                m = m[m["sprayed"] == seasons[choice]]
            m["chance"] = 100.0 * m["high_loss_days"] / m["rain_days"]
            m["Month"] = m["month"].map(lambda k: ad.MONTHS[int(k) - 1])
            m["Sprayed in"] = m["sprayed"].map(lambda v: v[:1].upper() + v[1:])
            shade = {"Spring (Feb-Apr)": colors()["cat"][0], "Autumn (Oct-Nov)": colors()["cat"][1]}
            names = [n for n in shade if n in set(m["Sprayed in"])] or list(dict.fromkeys(m["Sprayed in"]))
            show(alt.Chart(m, height=300).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("Month:N", sort=ad.MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Sprayed in:N", sort=names),
                y=alt.Y("chance:Q", title="High-loss days (% of rain days)"),
                color=alt.Color("Sprayed in:N", sort=names, title="Field sprayed in",
                                scale=alt.Scale(domain=names, range=[shade.get(n, colors()["cat"][2]) for n in names]),
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("Month:N"), alt.Tooltip("Sprayed in:N"),
                         alt.Tooltip("chance:Q", title="High-loss days (% of rain days)", format=".2f"),
                         alt.Tooltip("rain_days:Q", title="Rain days counted", format=",")]))
            st.caption("All rain days of a month together, small and large. So these shares are much lower than in the "
                       "table above, which looks at one rain class at a time. The risk is highest in the months right "
                       "after spraying.")
    with st.expander("The numbers as a table"):
        wide = grid.pivot(index="time", columns="rain", values="label").reindex(
            index=list(dict.fromkeys(grid["time"])), columns=list(dict.fromkeys(grid["rain"])))
        st.dataframe(wide.rename_axis("Time since spraying").reset_index(), hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 2: is the copy right?
# --------------------------------------------------------------------------- #
def year_range(values, fmt) -> str | None:
    """'Range over the test years: a to b.' from a list of numbers (None entries are skipped)."""
    v = [ad.number(x) for x in values]
    v = [x for x in v if x is not None]
    return f"Range over the test years: {fmt(min(v))} to {fmt(max(v))}." if v else None


def card(col, label, value, text, extra=None):
    with col:
        st.metric(label, value, border=True)
        st.caption(text + (f" {extra}" if extra else ""))


def tab_quality():
    res = SET["results"]
    cv, by_year = jsn(res / "cv_summary.json"), csv(res / "cv_by_year.csv", required=("test_year",))
    intro("How close is the copy to PRZM?",
          "We hid one year at a time from the copy, then compared its answers with PRZM's for that year.",
          "3, the fast copy, and 2, high-loss days")
    share = lambda v: ad.fmt_pct(v, 0, share=True)  # noqa: E731
    col_range = lambda key, fmt: (year_range(by_year[key], fmt)  # noqa: E731
                                  if by_year is not None and key in by_year.columns else None)
    limit, alarm = None, None
    if cv is None:
        st.info(NOT_YET.format(what="`cv_summary.json`"))
    else:
        pooled = cv.get("pooled", {})
        st.markdown("##### 1. Does it get the amounts right?")
        a, b, c = st.columns(3)
        card(a, "Runoff water", ad.fmt_r2(pooled.get("runoff_r2")),
             "Score from 0 to 1 (R²). 1 = the same as PRZM on every day.", col_range("runoff_r2", ad.fmt_r2))
        card(b, "Pesticide loss", ad.fmt_r2(pooled.get("loss_r2")),
             "The same score for the daily pesticide loss.", col_range("loss_r2", ad.fmt_r2))
        card(c, "Total loss found", share(pooled.get("loss_total_pred_over_true")),
             "All test days added up: the copy's total as a share of PRZM's total.",
             col_range("loss_total_pred_over_true", share))

        st.markdown("##### 2. Does it warn on the right days?")
        pick, note = st.columns([1, 2], gap="large")
        with pick:
            limit = limit_picker(LIMIT_KEYS[2], "A high-loss day loses at least this share of the dose")
        alarm = ad.alarm_scores(cv, limit)
        note.caption(f"That is {ad.fmt_gha(ad.limit_gha(limit, 2.4))} in one day at a dose of 2.4 kg/ha, and "
                     f"{ad.fmt_gha(ad.limit_gha(limit, 0.24))} at 0.24 kg/ha. The limit follows the dose because "
                     "the same amount in g/ha is harmless for one compound and serious for another. "
                     "Which share is serious depends on the compound; no value here is an official limit.")
        if alarm is None:
            st.info(NOT_YET.format(what="the alarm table by share of the dose in `cv_summary.json`"))
        else:
            per_year = list((alarm.get("by_year") or {}).values())
            a, b, c = st.columns(3)
            card(a, "Alarms that are right", share(alarm.get("precision")),
                 "When the copy warns of a high-loss day, how often PRZM agrees.",
                 year_range([ad.dig(y, "precision") for y in per_year], share))
            card(b, "High-loss days found", share(alarm.get("recall")),
                 "Of PRZM's high-loss days, how many the copy warns of.",
                 year_range([ad.dig(y, "recall") for y in per_year], share))
            card(c, "High-loss days in the test", ad.fmt_int(alarm.get("high_loss_days")),
                 f"Days on which PRZM lost at least {ad.fmt_pct_small(limit)} of the dose; "
                 f"the copy raised {ad.fmt_int(alarm.get('alarms'))} alarms.")

    st.markdown("##### 3. How fast is it?")
    secs = ad.number(ad.dig(jsn(res / "model_metrics.json"), "speed", "surrogate_seconds_per_10_year_run"))
    a, b, c = st.columns(3)
    card(a, "The copy", f"{secs:.2f} s" if secs is not None else "n/a", "One field over ten years of weather.")
    card(b, "PRZM", "about 3.4 s", "The same run in the simulator.")
    if secs:
        card(c, "Speed-up", f"about {3.4 / secs:,.0f} times", "PRZM's time divided by the copy's time.")

    # --- detail, folded away ---
    series = {"runoff_r2": "Runoff water (R²)", "loss_r2": "Pesticide loss (R²)"}
    parts = []
    if by_year is not None:
        for key, name in series.items():
            if key in by_year.columns:
                parts.append(pd.DataFrame({"year": by_year["test_year"].map(lambda y: ad.sim_year_text(y, short=True)), "score": name,
                                           "value": pd.to_numeric(by_year[key], errors="coerce")}))
    for key, name in [("precision", "Alarms that are right"), ("recall", "High-loss days found")]:
        years = ad.dig(alarm, "by_year") or {}
        if years:
            parts.append(pd.DataFrame({"year": [ad.sim_year_text(y, short=True) for y in years], "score": name,
                                       "value": [ad.number(ad.dig(v, key)) for v in years.values()]}))
    with st.expander("Year by year"):
        long = pd.concat(parts).dropna() if parts else pd.DataFrame()
        if long.empty:
            st.info(NOT_YET.format(what="`cv_by_year.csv`"))
        else:
            names = list(dict.fromkeys(long["score"]))
            low = ad.axis_floor(long["value"].min())
            show(alt.Chart(long, height=300).mark_line(point=alt.OverlayMarkDef(size=50), strokeWidth=2)
                 .encode(x=alt.X("year:O", title="Simulated year that was hidden from the copy (year of its weather)",
                                 axis=alt.Axis(labelAngle=0, labelLimit=140)),
                         y=alt.Y("value:Q", title="Score (1 = perfect)",
                                 scale=alt.Scale(domain=[low, 1], nice=False, zero=False)),
                         color=alt.Color("score:N", title=None, sort=names,
                                         scale=alt.Scale(domain=names, range=colors()["cat"][:len(names)]),
                                         legend=alt.Legend(orient="top", labelLimit=300)),
                         tooltip=[alt.Tooltip("year:O", title="Simulated year"), alt.Tooltip("score:N", title="Score"),
                                  alt.Tooltip("value:Q", title="Value", format=".3f")]))
            st.caption("A year holds only a handful of storms, so the scores differ between years. " + ad.YEAR_SHIFT_NOTE
                       + (f" The vertical axis runs from {low:g} to 1, not from 0, so small differences "
                          "look larger than they are." if low > 0 else ""))

    groups = [("by_spray_window", "By spray season", lambda k: k[:1].upper() + k[1:]),
              ("by_dose_kgha", "By dose", lambda k: f"{k} kg/ha ({1000 * float(k):,.0f} g/ha)")]
    if cv is not None and any(isinstance(cv.get(k), dict) for k, *_ in groups):
        with st.expander("By dose and by spray season"):
            for col, (key, title, name) in zip(st.columns(2), groups):
                part = cv.get(key)
                if not isinstance(part, dict):
                    continue
                rows = []
                for k, v in part.items():
                    try:
                        label = name(k)
                    except ValueError:
                        label = k
                    hit = ad.dig(alarm, key, k)
                    rows.append({"Group": label, "Rain days": ad.fmt_int(ad.dig(v, "rows")),
                                 "Pesticide loss (R²)": ad.fmt_r2(ad.dig(v, "loss_r2")),
                                 "High-loss days": ad.fmt_int(ad.dig(hit, "high_loss_days")),
                                 "Alarms right": share(ad.dig(hit, "precision")),
                                 "High-loss days found": share(ad.dig(hit, "recall"))})
                with col:
                    st.markdown(f"**{title}**")
                    st.dataframe(pd.DataFrame(rows), hide_index=True)
            if limit is not None:
                st.caption(f"High-loss days and alarms use the limit chosen above ({ad.fmt_pct_small(limit)} of the dose).")

    with st.expander("How the test works"):
        years = [int(y) for y in ad.dig(cv, "held_out_years", default=[]) if ad.number(y) is not None]
        if years:
            st.markdown(
                f"Each of {ad.sim_years_text(years)} was hidden once. The models learned "
                "from the other years. The weather files of the test fields were never used in training. "
                f"The test covers {ad.number(ad.dig(cv, 'rows_scored')) or 0:,.0f} rain days of single fields. "
                + ad.YEAR_SHIFT_NOTE)
        else:
            st.info(NOT_YET.format(what="`cv_summary.json`"))
        fig = SET["figures"] / "m2_loss_surrogate.png"
        if fig.is_file():
            st.image(str(fig), caption="Predicted against simulated pesticide loss (figure from the model report)")


# --------------------------------------------------------------------------- #
# Tab 3: spring or autumn?
# --------------------------------------------------------------------------- #
def tab_spray_date():
    res = SET["results"]
    intro("Does it matter when in the year you spray?",
          "These are PRZM's own results for all simulated fields and years, not predictions of the copy.",
          "2, explaining high losses")
    by_date = csv(res / "loss_by_spray_date.csv", required=("sprayed",), numeric=("mean_pct_of_dose_lost",))
    if by_date is None:
        st.info(NOT_YET.format(what="`loss_by_spray_date.csv`"))
    else:
        df = by_date[by_date["sprayed"] != "02 Feb 1-15"].sort_values("sprayed").copy()
        df["half"], df["season"] = df["sprayed"].map(ad.half_month), df["sprayed"].map(ad.season)
        seasons = list(dict.fromkeys(df["season"]))
        means = ad.season_means(df)
        spring, autumn = means.get("Spring (Feb-Apr)"), means.get("Autumn (Oct-Nov)")
        if spring and autumn and spring["mean"] > 0:
            pct = lambda v: f"{v:.2f}%"  # noqa: E731
            between = lambda m: f"Between {pct(m['low'])} and {pct(m['high'])}, depending on the half-month."  # noqa: E731
            a, b, c = st.columns(3)
            card(a, "Sprayed in spring", pct(spring["mean"]) + " of the dose",
                 "Mean share of the dose lost in the season after spraying.", between(spring))
            card(b, "Sprayed in autumn", pct(autumn["mean"]) + " of the dose",
                 "Mean share of the dose lost in the season after spraying.", between(autumn))
            card(c, "Autumn compared with spring", ad.ratio_text(autumn["mean"] / spring["mean"]),
                 "Mean share lost after autumn spraying divided by the mean after spring spraying.")
        tips = [alt.Tooltip("half:N", title="Sprayed"),
                alt.Tooltip("mean_pct_of_dose_lost:Q", title="Mean % of dose lost", format=".3f")]
        tips += [alt.Tooltip(f"{c}:Q", title=t, format=f) for c, t, f in
                 [("seasons", "Simulated seasons", ","), ("mean_loss_gha", "Mean loss (g/ha)", ".2f")] if c in df]
        st.markdown("##### Share of the dose lost, by half-month of spraying")
        show(alt.Chart(df, height=280).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("half:N", sort=list(df["half"]), title="Sprayed in", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("mean_pct_of_dose_lost:Q", title="Mean share of the dose lost (%)"),
            color=alt.Color("season:N", title=None, scale=alt.Scale(domain=seasons, range=colors()["cat"][:len(seasons)]),
                            legend=alt.Legend(orient="top")),
            tooltip=tips))
        st.caption("A higher bar means more pesticide washed off. Each bar: the mean over all simulated fields "
                   "and years sprayed in that half-month.")
    st.markdown("**Why?** In the simulator the crop emerges on 12 November. Before that the field counts as "
                "stubble and more of the rain runs off. So the step in mid-November is a setting of the simulated "
                "scenario, not a law of nature.")

    after = csv(res / "loss_after_spraying.csv", required=("sprayed", "days_after_spraying"),
                numeric=("rain_mm", "runoff_mm", "pct_of_dose_per_mm_runoff"))
    with st.expander("The evidence: the first 30 days after spraying"):
        if after is None:
            st.info(NOT_YET.format(what="`loss_after_spraying.csv`"))
            return
        first = after[(after["days_after_spraying"].astype(str) == "0-30") & (after["sprayed"] != "02 Feb 1-15")]
        first = first.sort_values("sprayed").assign(half=lambda d: d["sprayed"].map(ad.half_month))
        if first.empty:
            st.info(NOT_YET.format(what="the 0-30 day rows"))
            return
        first["season"] = first["sprayed"].map(ad.season)
        seasons = list(dict.fromkeys(first["season"]))
        colour = alt.Color("season:N", title=None, legend=None,
                           scale=alt.Scale(domain=seasons, range=colors()["cat"][:len(seasons)]))
        parts = [("rain_mm", "1. Rain in the first 30 days (mm)", ".0f"),
                 ("runoff_mm", "2. Water that runs off in the first 30 days (mm)", ".1f"),
                 ("pct_of_dose_per_mm_runoff", "3. Share of the dose lost per mm of runoff (%)", ".3f")]
        for k, title, fmt in parts:     # three measures with different units: three charts, one under the other
            st.markdown(f"**{title}**")
            show(alt.Chart(first, height=150).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("half:N", sort=list(first["half"]), title=None, axis=alt.Axis(labelAngle=0, labelLimit=120)),
                y=alt.Y(f"{k}:Q", title=None, axis=alt.Axis(format=fmt, tickCount=4)), color=colour,
                tooltip=[alt.Tooltip("half:N", title="Sprayed"), alt.Tooltip(f"{k}:Q", title=title, format=fmt)]))
        st.caption("Blue: spring spraying, orange: autumn spraying (as in the chart above).")
        st.markdown(
            "- **One millimetre of runoff carries about the same share of the dose whenever you spray** (chart 3).\n"
            "- **What differs is how much water runs off in the first month** (chart 2).")


# --------------------------------------------------------------------------- #
# Tab 4: 45 years of weather
# --------------------------------------------------------------------------- #
def yearly(folder: Path):
    return csv(folder / "france_by_year.csv", required=("app_year",), numeric=("app_year", "loss_gha_mean"))


def tab_france():
    res = SET["results"]
    intro("What would 45 years of real weather have done?",
          "The copy was run on the weather of 1979-2024 for every field of the study, all over France. "
          "PRZM would need hours for this.", "3, the fast copy put to use")
    folders = ad.find_scenarios(res)
    if not folders:
        st.info(NOT_YET.format(what="`france_by_year.csv`"))
        return
    summaries = {f: jsn(f / "france_summary.json") for f in folders}
    labels = {ad.scenario_short(summaries[f], f): f for f in folders}
    if len(labels) < len(folders):                     # two scenarios with the same spray day: use the long names
        labels = {ad.scenario_label(f, summaries[f], res): f for f in folders}
    choice = st.radio("Scenario", list(labels), horizontal=True) if len(labels) > 1 else next(iter(labels))
    folder, summary = labels[choice], summaries[labels[choice]]
    fields = ad.dig(summary, "fields")
    st.markdown(f"This run assumes every field is **{ad.spraying_text(ad.dig(summary, 'spraying'))}**, every year"
                + (f" ({int(fields):,} fields)." if ad.number(fields) else "."))
    st.caption("Years here are real calendar years. " + ad.YEAR_SHIFT_NOTE + " So the training years are 2006-2015 "
               f"here, and the tab \"{TAB_QUALITY}\" names its test years both ways, for example "
               f"{ad.sim_year_text(1991)}.")

    periods = ad.dig(summary, "by_period")
    if isinstance(periods, dict) and periods:
        periods = dict(sorted(periods.items(), key=lambda kv: ad.first_year(kv[0])))    # oldest period first
        for col, (name, p) in zip(st.columns(len(periods)), periods.items()):
            n, rain = ad.number(ad.dig(p, "years")), ad.number(ad.dig(p, "rain_mm_mean"))
            card(col, name[:1].upper() + name[1:], ad.fmt_gha(ad.dig(p, "loss_gha_mean")),
                 "Mean loss per field and year" + (f" over {n:.0f} years" if n else "")
                 + (f"; {rain:.0f} mm of rain a year." if rain else "."))
    elif summary is None:
        st.info(NOT_YET.format(what="`france_summary.json`"))
    worst = ad.dig(summary, "worst_years_by_mean_loss")
    if isinstance(worst, dict) and worst:
        st.markdown("**Worst five years** (mean loss per field): "
                    + ", ".join(f"{y} ({ad.fmt_gha(v)})" for y, v in list(worst.items())[:5]) + ".")

    c = colors()
    by_year = yearly(folder)
    if by_year is None:
        st.info(NOT_YET.format(what="`france_by_year.csv`"))
    else:
        st.markdown("##### Pesticide loss per field, year by year")
        layers = []
        years = alt.Scale(domain=[by_year["app_year"].min(), by_year["app_year"].max()], nice=False, zero=False)
        if {"loss_gha_p10", "loss_gha_p90"} <= set(by_year.columns):
            layers.append(alt.Chart(by_year).mark_area(opacity=0.2, color=c["cat"][0]).encode(
                x=alt.X("app_year:Q", scale=years), y="loss_gha_p10:Q", y2="loss_gha_p90:Q"))
        lines = [k for k in ("loss_gha_mean", "loss_gha_median") if k in by_year.columns]
        names = {"loss_gha_mean": "Mean over fields", "loss_gha_median": "Median field"}
        long = by_year.melt(id_vars="app_year", value_vars=lines, var_name="series", value_name="gha")
        long["series"] = long["series"].map(names)
        long["gha"] = pd.to_numeric(long["gha"], errors="coerce")
        layers.append(alt.Chart(long.dropna()).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X("app_year:Q", title="Year of spraying", axis=alt.Axis(format="d"), scale=years),
            y=alt.Y("gha:Q", title="Loss in the year after spraying (g/ha)"),
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=list(names.values()), range=c["cat"][:2]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("app_year:Q", title="Year", format="d"), alt.Tooltip("series:N", title=""),
                     alt.Tooltip("gha:Q", title="g/ha", format=".2f")]))
        show(alt.layer(*layers).properties(height=320))
        st.caption("A peak is a year with heavy rain soon after spraying. Shaded band: 8 in 10 fields fall inside "
                   "it. The mean is above the median because a few fields lose a lot.")

    if len(folders) >= 2:
        st.markdown("##### The scenarios side by side")
        rows = []
        for name, f in labels.items():
            d = yearly(f)
            if d is not None:
                rows.append(d[["app_year", "loss_gha_mean"]].assign(scenario=name))
        if len(rows) < 2:
            st.info(NOT_YET.format(what="a second `france_by_year.csv`"))
        else:
            both = pd.concat(rows)
            names = list(dict.fromkeys(both["scenario"]))
            span = alt.Scale(domain=[both["app_year"].min(), both["app_year"].max()], nice=False, zero=False)
            show(alt.Chart(both, height=280).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
                x=alt.X("app_year:Q", title="Year of spraying", axis=alt.Axis(format="d"), scale=span),
                y=alt.Y("loss_gha_mean:Q", title="Mean loss per field (g/ha)"),
                color=alt.Color("scenario:N", title=None, scale=alt.Scale(domain=names, range=c["cat"][:len(names)]),
                                legend=alt.Legend(orient="top", labelLimit=400)),
                tooltip=[alt.Tooltip("app_year:Q", title="Year", format="d"), "scenario:N",
                         alt.Tooltip("loss_gha_mean:Q", title="g/ha", format=".2f")]))
            mean = both.groupby("scenario", sort=False)["loss_gha_mean"].mean()
            st.caption("Mean over all years: " + "; ".join(f"{k}: {ad.fmt_gha(v)}" for k, v in mean.items()) + ".")

    grid = csv(folder / "france_by_grid.csv", numeric=("LONGITUDE", "LATITUDE", "loss_gha_per_year"))
    with st.expander("Map: where the loss is highest"):
        if grid is None:
            st.info(NOT_YET.format(what="`france_by_grid.csv`"))
        else:
            tips = [alt.Tooltip("loss_gha_per_year:Q", title="Loss (g/ha per year)", format=".2f")]
            tips += [alt.Tooltip(f"{k}:Q", title=t, format=",.0f") for k, t in
                     [("fields", "Fields"), ("rain_mm_per_year", "Rain (mm per year)")] if k in grid.columns]
            show(alt.Chart(grid, height=520).mark_circle(size=40, opacity=0.9).encode(
                longitude="LONGITUDE:Q", latitude="LATITUDE:Q",
                color=alt.Color("loss_gha_per_year:Q", title="g/ha per year", scale=alt.Scale(range=c["seq"])),
                tooltip=tips).project(type="mercator"))
            st.caption("Each dot is a 25 km weather cell; a darker dot means more pesticide lost per field and year "
                       f"({choice}).")


# --------------------------------------------------------------------------- #
# Tab 5: about
# --------------------------------------------------------------------------- #
def tab_about(models):
    checked = ad.spray_check_about(jsn(ad.SPRAY_CHECK_FILE))
    check_line = f"- How often the answer of \"{TAB_FARMER}\" is wrong: {checked}\n" if checked else ""
    st.markdown(f"""
#### What this is
PRZM is a simulator that computes how much pesticide washes off a field with rain.
RunoffWatch is a machine-learning copy of it: it gives almost the same answers in a fraction of the time.
It learned from thousands of PRZM runs for real fields in France.

#### How to use this app
| Tab | The question it answers | What you do |
|---|---|---|
| {TAB_FARMER} | Should I spray, and on which day? | Type where the field is; the app gets the weather and the forecast itself |
| {TAB_ADVISOR} | Which spray day loses the least pesticide? | The same with your own weather table and more soil settings |
| {TAB_RISK} | How much rain after spraying is dangerous? | Read the rule of thumb and the table; choose spring or autumn |
| {TAB_QUALITY} | How close is the copy to PRZM? | Read the cards; move the high-loss limit |
| {TAB_SEASON} | Does it matter when in the year you spray? | Read the cards and the bar chart |
| {TAB_FRANCE} | What would 45 years of real weather have done? | Choose the spray day of the scenario |

Only the first two tabs compute something new. The other tabs show results that were computed before.

#### The four project tasks
| Task | What it does | Where in the app |
|---|---|---|
| 1. Data check | Find the simulations that are broken and keep only trusted ones | This tab (numbers below) |
| 2. High-loss days | Warn of days that lose a large share of the dose, and explain them | "{TAB_RISK}", "{TAB_QUALITY}" (alarms), "{TAB_SEASON}" |
| 3. Fast copy of PRZM | Predict daily runoff and pesticide loss | "{TAB_QUALITY}", "{TAB_FRANCE}" |
| 4. Spray-day advisor | Compare candidate spray days for one field | "{TAB_FARMER}", "{TAB_ADVISOR}" |

#### What is a high-loss day?
A day on which the field loses at least a chosen share of the dose, {ad.fmt_pct_small(DEFAULT_SHARE_OF_DOSE_PCT)} to start with.
The limit follows the dose because doses differ a lot between compounds: one gram per hectare is nothing for a
herbicide sprayed at kilograms per hectare, and serious for an insecticide sprayed at a few grams.
{ad.FOCUS_LIMIT_NOTE} (FOCUS surface water scenarios report, section 6.2.3.)
Which share is serious depends on the compound. No value in this app is an official limit.

#### Limits
- One substance (Flufenacet) and one crop (winter cereals).
- A fixed crop calendar: the crop emerges on 12 Nov every year.
- Only doses the models have seen can be entered (below). A spray day outside the trained windows is still
  a guess. Compounds sprayed at a few grams per hectare are outside the dose range.
- Weak on the most extreme rain days (80 mm or more in a day).
- Some settings of the simulator are still to be confirmed by the model owner in Landau.
- The advisor was not tested as a decision tool with farmers or advisers.
- "{TAB_FARMER}" depends on a weather forecast. A rain forecast beyond about five days is weak, and the app
  shows one forecast, not a range. It needs the internet: the place name and the coordinates, rounded to
  about 1 km, are sent to the weather service Open-Meteo.
- Everything copies a model; nothing here is a field measurement.
{check_line}""")
    st.markdown("#### Loaded models")
    st.markdown(f"Model set: **{SET['name']}**, from `{SET['models']}`; results from `{SET['results']}`.")
    if models is None:
        st.info("The models are not loaded, so their training range is not shown.")
    else:
        on = ad.dig(models["meta"], "trained_on", default={}) or {}
        st.markdown(f"Trained on: {on.get('application', 'not stated')}.\n" + ad.spray_limits(models["meta"]))
    q = jsn(SET["results"] / "quality_summary.json")
    trusted, folders = ad.number(ad.dig(q, "trusted_runs")), ad.number(ad.dig(q, "folders"))
    if trusted and folders:
        st.markdown(f"Data check (task 1): {trusted:,.0f} of {folders:,.0f} simulated fields were trusted and used.")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main():
    st.title("RunoffWatch")
    st.markdown("A fast machine-learning copy of the pesticide-runoff simulator PRZM. "
                "Each tab answers one question; start with the first.")
    models, error = get_models()
    pages = [lambda: tab_farmer(models, error), lambda: tab_advisor(models, error), tab_risk, tab_quality,
             tab_spray_date, tab_france,
             lambda: tab_about(models)]              # same order as TABS
    for tab, page in zip(st.tabs(TABS), pages):
        with tab:
            page()


main()
