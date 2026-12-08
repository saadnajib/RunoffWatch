"""
Daily weather for one place from the public Open-Meteo service: the last weeks and the forecast.

The spray-day advisor needs two things: what the weather was in the weeks before spraying (how wet
the soil is) and what it will be in the days after (the forecast). This module gets both in one
request, so a user only has to say where the field is.

    place = find_place("Orléans")[0]
    weather = fetch_daily(place["latitude"], place["longitude"])     # rain_mm, temp_c, one row per day
    weather.attrs["today"]                                           # first day of the forecast

What leaves the computer: the place name that was typed (to the place search) and the coordinates,
rounded to two decimals (about 1 km), to the weather request. Nothing else.

Open-Meteo is free for non-commercial use without a key; its data is offered under CC BY 4.0, so the
app names it as the source. A rain forecast beyond about five days is weak, however good the model
that uses it. Network errors and a busy service raise WeatherError with a text a user can act on.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from pathlib import Path

import pandas as pd

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PLACE_URL = "https://geocoding-api.open-meteo.com/v1/search"
SOURCE = "Weather data by Open-Meteo.com"
PAST_DAYS = 92            # the most the forecast service gives; enough to look back over a whole spray season
SHORT_PAST_DAYS = 45      # asked for when the service refuses the long look back
FORECAST_DAYS = 16        # the most the forecast service gives
MIN_PAST_DAYS = 30        # the models look at the rain of the last 30 days
MAX_GAP_DAYS = 3          # a hole in the past of up to this many days is bridged
RETRY_PAUSES = (1.5, 3.0)  # seconds to wait before asking again when the service is down for a moment
_sleep = time.sleep        # (tests replace this, so that they do not wait)


class WeatherError(RuntimeError):
    """The weather could not be fetched or understood; the message is written for the user."""


def _get(url: str, params: dict, timeout: float) -> dict:
    """One request, as a dict. A service that is down for a moment (502, 503, 504, no answer) is asked again
    after a short pause; every failure ends as a WeatherError with a text for the user."""
    full = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full, headers={"User-Agent": "runoffwatch"})
    for pause in (*RETRY_PAUSES, None):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                data = json.load(reply)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise WeatherError("The weather service is busy (too many requests from this network). "
                                   "Try again in a minute.") from None
            if e.code not in (502, 503, 504):
                raise WeatherError(f"The weather service answered with an error ({e.code}).") from None
            if pause is None:
                raise WeatherError(f"The weather service is not available right now (error {e.code}). "
                                   "That is on the service's side. Try again in a minute.") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if pause is None:
                raise WeatherError("The weather service could not be reached. Check the internet connection.") from None
        except ValueError:
            raise WeatherError("The weather service sent an answer that could not be read.") from None
        _sleep(pause)
    if not isinstance(data, dict) or data.get("error"):
        reason = data.get("reason", "no reason given") if isinstance(data, dict) else "no reason given"
        raise WeatherError(f"The weather service refused the request: {reason}")
    return data


def save_table(table: pd.DataFrame, path: str | Path, fetched) -> None:
    """Keep a fetched weather table on disk, so that the app has something to show when the service is down."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attrs = {k: v for k, v in table.attrs.items() if k not in ("today", "days_without_rain")}
    data = {"fetched": pd.Timestamp(fetched).isoformat(), "today": pd.Timestamp(table.attrs["today"]).strftime("%Y-%m-%d"),
            "days_without_rain": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in table.attrs.get("days_without_rain", [])],
            "attrs": attrs, "dates": [d.strftime("%Y-%m-%d") for d in table.index],
            "rain_mm": [float(v) for v in table["rain_mm"]], "temp_c": [float(v) for v in table["temp_c"]]}
    path.write_text(json.dumps(data))


def load_table(path: str | Path) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """The table kept by `save_table` and the time it was fetched; None if there is none or it cannot be read."""
    try:
        data = json.loads(Path(path).read_text())
        table = pd.DataFrame({"rain_mm": data["rain_mm"], "temp_c": data["temp_c"]},
                             index=pd.to_datetime(pd.Series(data["dates"])).rename("date")).astype(float)
        today = pd.Timestamp(data["today"])
        if table.empty or table.isna().any().any() or today not in table.index:
            return None
        table.attrs.update(data.get("attrs") or {})
        table.attrs["today"] = today
        table.attrs["days_without_rain"] = [pd.Timestamp(d) for d in data.get("days_without_rain", [])]
        return table, pd.Timestamp(data["fetched"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


EUROPE = {"lat": (34.0, 72.0), "lon": (-25.0, 45.0)}       # a rough box around Europe, for the "swapped?" note


def in_europe(lat: float, lon: float) -> bool:
    return EUROPE["lat"][0] <= lat <= EUROPE["lat"][1] and EUROPE["lon"][0] <= lon <= EUROPE["lon"][1]


def parse_coordinates(text: str, notes: list | None = None) -> tuple[float, float] | None:
    """'47.90, 1.90' (latitude, longitude) -> (47.9, 1.9); None if the text is not two numbers in range.

    `notes`: a list to add a note to when the point lies outside Europe but would lie inside it with latitude
    and longitude the other way round ('1.90, 47.90'). The numbers are still taken as given."""
    m = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*[,;\s]\s*(-?\d+(?:[.,]\d+)?)\s*", str(text))
    if not m:
        return None
    lat, lon = (float(g.replace(",", ".")) for g in m.groups())
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if notes is not None and not in_europe(lat, lon) and in_europe(lon, lat):
        notes.append(f"Latitude {lat:.2f}, longitude {lon:.2f} lies outside Europe: latitude and longitude swapped? "
                     f"Type the latitude first, for example {lon:.2f}, {lat:.2f}.")
    return lat, lon


def place_label(place: dict) -> str:
    """'Orléans, Centre-Val de Loire, France' from one result of the place search."""
    parts = [place.get("name"), place.get("admin1"), place.get("country")]
    return ", ".join(dict.fromkeys(str(p) for p in parts if p))


def distinct_labels(places: list[dict]) -> list[str]:
    """The labels of `find_place` results, made different where two are equal: first with the district
    (`admin2`, if the place search gave one), then with the coordinates rounded to two decimals."""
    labels = [str(p.get("label", "")) for p in places]
    twice = lambda xs: {x for x in xs if xs.count(x) > 1}
    same = twice(labels)
    labels = [f"{x} ({p['admin2']})" if x in same and p.get("admin2") else x for x, p in zip(labels, places)]
    same = twice(labels)
    return [f"{x} ({p['latitude']:.2f}, {p['longitude']:.2f})" if x in same else x for x, p in zip(labels, places)]


def find_place(name: str, count: int = 5, timeout: float = 15) -> list[dict]:
    """Places with this name, best match first: [{"label", "latitude", "longitude", "country_code"}, ...],
    with "admin2" (the district) when the place search gives one.

    Two numbers ('47.90, 1.90') are taken as latitude and longitude, without asking the service; when they
    look swapped, the place also has "notes" (a list of texts for the user).
    An empty list means the service knows no place of that name.
    """
    name = str(name).strip()
    if not name:
        return []
    notes = []
    coords = parse_coordinates(name, notes)
    if coords is not None:
        place = {"label": f"{coords[0]:.2f}, {coords[1]:.2f}", "latitude": coords[0], "longitude": coords[1],
                 "country_code": None}
        return [{**place, "notes": notes} if notes else place]
    data = _get(PLACE_URL, {"name": name, "count": count, "language": "en", "format": "json"}, timeout)
    out = []
    for p in data.get("results") or []:
        try:
            place = {"label": place_label(p), "latitude": float(p["latitude"]), "longitude": float(p["longitude"]),
                     "country_code": p.get("country_code")}
            out.append({**place, "admin2": str(p["admin2"])} if p.get("admin2") else place)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def parse_daily(payload: dict, past_days: int, min_past_days: int | None = None) -> pd.DataFrame:
    """The service's answer as a daily table without gaps (index `date`; rain_mm, temp_c).

    The service does not always have every day. What is done about it:

    * the forecast ends at the first day that is not complete;
    * short holes in the past (up to MAX_GAP_DAYS days) are bridged: the temperature is drawn between
      its neighbours, and days without a rain value count as dry. Those days are listed in
      `.attrs["days_without_rain"]`, so the app can say so;
    * a longer hole in the past is where the table starts.

    The models need `min_past_days` (default MIN_PAST_DAYS) complete days before today; with fewer,
    WeatherError says how many there are. `.attrs["today"]` is the first forecast day at the place.
    """
    min_past_days = MIN_PAST_DAYS if min_past_days is None else min_past_days
    daily = payload.get("daily") if isinstance(payload, dict) else None
    try:
        table = pd.DataFrame({"rain_mm": pd.to_numeric(pd.Series(daily["precipitation_sum"]), errors="coerce"),
                              "temp_c": pd.to_numeric(pd.Series(daily["temperature_2m_mean"]), errors="coerce")})
        table.index = pd.to_datetime(pd.Series(daily["time"])).rename("date")
    except (KeyError, TypeError, ValueError):
        raise WeatherError("The weather service sent an answer without daily rain and temperature.") from None
    if len(table) <= past_days:
        raise WeatherError("The weather service sent no forecast days.")
    if (table.index[-1] - table.index[0]).days != len(table) - 1 or not table.index.is_monotonic_increasing:
        raise WeatherError("The weather service sent a table in which calendar days are missing.")
    today = table.index[past_days]
    # short holes in the temperature are harmless: draw a line between the neighbours
    table["temp_c"] = table["temp_c"].interpolate(limit=MAX_GAP_DAYS, limit_area="inside")
    ok = table.notna().all(axis=1).to_numpy()
    if not ok[past_days]:
        raise WeatherError("The weather service sent no forecast for today.")
    end = past_days
    while end + 1 < len(table) and ok[end + 1]:                 # the forecast ends at the first incomplete day
        end += 1
    start, dry, i = past_days, [], past_days - 1
    while i >= 0:                                               # walk back from yesterday
        if ok[i]:
            start, i = i, i - 1
            continue
        j = i
        while j >= 0 and not ok[j]:
            j -= 1
        hole = table.iloc[j + 1:i + 1]
        if j < 0 or i - j > MAX_GAP_DAYS or hole["temp_c"].isna().any():
            break                                               # a long hole, or the start of what the service has
        dry += list(hole.index)
        i = j
    n_past = past_days - start
    if n_past < min_past_days:
        missing = int((~ok[:past_days]).sum())
        raise WeatherError(f"The weather service has only {n_past} complete days before today at this place "
                           f"({missing} of {past_days} past days lack rain or temperature); {min_past_days} are needed.")
    table = table.iloc[start:end + 1].copy()
    table["rain_mm"] = table["rain_mm"].fillna(0.0).clip(lower=0)
    table.attrs["today"] = today
    table.attrs["days_without_rain"] = sorted(dry)
    return table


def fetch_daily(latitude: float, longitude: float, past_days: int = PAST_DAYS, forecast_days: int = FORECAST_DAYS,
                timeout: float = 25) -> pd.DataFrame:
    """Daily rain and mean temperature at a place: `past_days` before today, today, and the forecast.

    The coordinates are rounded to two decimals before they are sent. Besides `today`, `.attrs` holds
    `grid_latitude`, `grid_longitude` and `elevation_m` of the weather cell that answered, and `timezone`.
    """
    lat, lon = round(float(latitude), 2), round(float(longitude), 2)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise WeatherError("Latitude must lie between -90 and 90, longitude between -180 and 180.")
    params = {"latitude": lat, "longitude": lon, "daily": "precipitation_sum,temperature_2m_mean",
              "past_days": int(past_days), "forecast_days": int(forecast_days), "timezone": "auto"}
    try:
        payload = _get(FORECAST_URL, params, timeout)
    except WeatherError as e:
        if "refused" not in str(e) or "past" not in str(e).lower() or past_days <= SHORT_PAST_DAYS:
            raise
        past_days = SHORT_PAST_DAYS          # should the service give fewer past days one day: enough for the next days
        payload = _get(FORECAST_URL, {**params, "past_days": past_days}, timeout)
    table = parse_daily(payload, int(past_days))
    table.attrs.update({"grid_latitude": payload.get("latitude"), "grid_longitude": payload.get("longitude"),
                        "elevation_m": payload.get("elevation"), "timezone": payload.get("timezone")})
    return table
