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
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PLACE_URL = "https://geocoding-api.open-meteo.com/v1/search"
SOURCE = "Weather data by Open-Meteo.com"
PAST_DAYS = 92            # the most the forecast service gives; enough to look back over a whole spray season
SHORT_PAST_DAYS = 45      # asked for when the service refuses the long look back
FORECAST_DAYS = 16        # the most the forecast service gives


class WeatherError(RuntimeError):
    """The weather could not be fetched or understood; the message is written for the user."""


def _get(url: str, params: dict, timeout: float) -> dict:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(full, headers={"User-Agent": "runoffwatch"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise WeatherError("The weather service is busy (too many requests from this network). "
                               "Try again in a minute.") from None
        raise WeatherError(f"The weather service answered with an error ({e.code}).") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise WeatherError("The weather service could not be reached. Check the internet connection.") from None
    except ValueError:
        raise WeatherError("The weather service sent an answer that could not be read.") from None
    if not isinstance(data, dict) or data.get("error"):
        reason = data.get("reason", "no reason given") if isinstance(data, dict) else "no reason given"
        raise WeatherError(f"The weather service refused the request: {reason}")
    return data


def parse_coordinates(text: str) -> tuple[float, float] | None:
    """'47.90, 1.90' (latitude, longitude) -> (47.9, 1.9); None if the text is not two numbers in range."""
    m = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)?)\s*[,;\s]\s*(-?\d+(?:[.,]\d+)?)\s*", str(text))
    if not m:
        return None
    lat, lon = (float(g.replace(",", ".")) for g in m.groups())
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def place_label(place: dict) -> str:
    """'Orléans, Centre-Val de Loire, France' from one result of the place search."""
    parts = [place.get("name"), place.get("admin1"), place.get("country")]
    return ", ".join(dict.fromkeys(str(p) for p in parts if p))


def find_place(name: str, count: int = 5, timeout: float = 15) -> list[dict]:
    """Places with this name, best match first: [{"label", "latitude", "longitude", "country_code"}, ...].

    Two numbers ('47.90, 1.90') are taken as latitude and longitude, without asking the service.
    An empty list means the service knows no place of that name.
    """
    name = str(name).strip()
    if not name:
        return []
    coords = parse_coordinates(name)
    if coords is not None:
        return [{"label": f"{coords[0]:.2f}, {coords[1]:.2f}", "latitude": coords[0], "longitude": coords[1],
                 "country_code": None}]
    data = _get(PLACE_URL, {"name": name, "count": count, "language": "en", "format": "json"}, timeout)
    out = []
    for p in data.get("results") or []:
        try:
            out.append({"label": place_label(p), "latitude": float(p["latitude"]), "longitude": float(p["longitude"]),
                        "country_code": p.get("country_code")})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def parse_daily(payload: dict, past_days: int) -> pd.DataFrame:
    """The service's answer as a daily table (index `date`; rain_mm, temp_c).

    Days at the end for which the forecast is not complete yet are cut off. A gap in the middle is an
    error: the models need every day. `.attrs["today"]` is the first forecast day at the place.
    """
    daily = payload.get("daily") if isinstance(payload, dict) else None
    try:
        table = pd.DataFrame({"rain_mm": pd.to_numeric(pd.Series(daily["precipitation_sum"]), errors="coerce"),
                              "temp_c": pd.to_numeric(pd.Series(daily["temperature_2m_mean"]), errors="coerce")})
        table.index = pd.to_datetime(pd.Series(daily["time"])).rename("date")
    except (KeyError, TypeError, ValueError):
        raise WeatherError("The weather service sent an answer without daily rain and temperature.") from None
    if len(table) <= past_days:
        raise WeatherError("The weather service sent no forecast days.")
    today = table.index[past_days]
    complete = table.notna().all(axis=1)
    table = table.loc[:complete[complete].index.max()] if complete.any() else table.iloc[:0]
    if table.empty or table.isna().any().any() or table.index[-1] < today:
        raise WeatherError("The weather service sent a table with missing days.")
    if (table.index[-1] - table.index[0]).days != len(table) - 1:
        raise WeatherError("The weather service sent a table with missing days.")
    table["rain_mm"] = table["rain_mm"].clip(lower=0)
    table.attrs["today"] = today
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
