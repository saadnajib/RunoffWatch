"""Tests for runoffwatch.weather: reading the weather service's answers. No test touches the network."""

from __future__ import annotations

import io
import json
import urllib.error

import pandas as pd
import pytest

from runoffwatch import weather as wx


def payload(days=10, past=6, rain=None, temp=None, start="2026-03-01"):
    time = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=days)]
    return {"latitude": 47.89, "longitude": 1.89, "elevation": 110.0, "timezone": "Europe/Paris",
            "daily": {"time": time, "precipitation_sum": rain if rain is not None else [float(i % 3) for i in range(days)],
                      "temperature_2m_mean": temp if temp is not None else [5.0 + i for i in range(days)]}}, past


def test_parse_daily_makes_a_daily_table_and_knows_today():
    data, past = payload()
    t = wx.parse_daily(data, past)
    assert list(t.columns) == ["rain_mm", "temp_c"] and len(t) == 10 and t.index.name == "date"
    assert t.index[0] == pd.Timestamp("2026-03-01") and t.attrs["today"] == pd.Timestamp("2026-03-07")
    assert t["rain_mm"].tolist()[:4] == [0.0, 1.0, 2.0, 0.0] and t["temp_c"].iloc[-1] == 14.0


def test_parse_daily_cuts_unfinished_forecast_days_and_refuses_gaps():
    data, past = payload(rain=[0, 1, 2, 0, 1, 2, 0, 1, None, None], temp=[5.0] * 9 + [None])
    t = wx.parse_daily(data, past)
    assert len(t) == 8 and t.index[-1] == pd.Timestamp("2026-03-08")          # the two unfinished days are gone
    data, past = payload(rain=[0, 1, None, 0, 1, 2, 0, 1, 2, 0])              # a hole in the middle
    with pytest.raises(wx.WeatherError, match="missing days"):
        wx.parse_daily(data, past)
    data, past = payload(rain=[0, 1, 2, 0, 1, 2] + [None] * 4)                # nothing from today on
    with pytest.raises(wx.WeatherError, match="missing days"):
        wx.parse_daily(data, past)
    data, past = payload(days=6, past=6)
    with pytest.raises(wx.WeatherError, match="no forecast days"):
        wx.parse_daily(data, past)
    for bad in ({}, {"daily": {"time": ["2026-03-01"]}}, None, {"daily": None}):
        with pytest.raises(wx.WeatherError, match="without daily rain and temperature"):
            wx.parse_daily(bad, 0)
    data, past = payload(rain=[-0.1] + [1.0] * 9)
    assert wx.parse_daily(data, past)["rain_mm"].min() == 0.0                 # no negative rain


def test_coordinates_and_place_names():
    assert wx.parse_coordinates("47.90, 1.90") == (47.9, 1.9)
    assert wx.parse_coordinates(" 47.9 ; 1.9 ") == (47.9, 1.9) and wx.parse_coordinates("-33.5 151") == (-33.5, 151.0)
    for text in ("Orléans", "95, 3", "47.9", "47.9, 1.9, 3", ""):
        assert wx.parse_coordinates(text) is None
    assert wx.place_label({"name": "Orléans", "admin1": "Centre-Val de Loire", "country": "France"}) == (
        "Orléans, Centre-Val de Loire, France")
    assert wx.place_label({"name": "Luxembourg", "admin1": "Luxembourg", "country": "Luxembourg"}) == "Luxembourg"
    assert wx.find_place("  ") == []
    assert wx.find_place("47.90, 1.90") == [{"label": "47.90, 1.90", "latitude": 47.9, "longitude": 1.9,
                                             "country_code": None}]            # no request needed for numbers


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_requests_send_rounded_coordinates_and_read_the_answer(monkeypatch):
    seen = []

    def urlopen(request, timeout):
        seen.append(request.full_url)
        if "geocoding" in request.full_url:
            return Reply(json.dumps({"results": [{"name": "Orléans", "admin1": "Centre-Val de Loire", "country": "France",
                                                  "latitude": 47.90248, "longitude": 1.90407, "country_code": "FR"},
                                                 {"name": "broken"}]}).encode())
        data, _ = payload(days=wx.PAST_DAYS + wx.FORECAST_DAYS)
        return Reply(json.dumps(data).encode())

    monkeypatch.setattr(wx.urllib.request, "urlopen", urlopen)
    places = wx.find_place("Orléans")
    assert places == [{"label": "Orléans, Centre-Val de Loire, France", "latitude": 47.90248, "longitude": 1.90407,
                       "country_code": "FR"}]                                 # the entry without coordinates is skipped
    t = wx.fetch_daily(places[0]["latitude"], places[0]["longitude"])
    assert "latitude=47.9&longitude=1.9&" in seen[-1] and "47.90248" not in seen[-1]       # about 1 km, not the exact spot
    assert f"past_days={wx.PAST_DAYS}" in seen[-1] and f"forecast_days={wx.FORECAST_DAYS}" in seen[-1]
    assert len(t) == wx.PAST_DAYS + wx.FORECAST_DAYS and t.attrs["today"] == t.index[wx.PAST_DAYS]
    assert t.attrs["grid_latitude"] == 47.89 and t.attrs["timezone"] == "Europe/Paris"
    with pytest.raises(wx.WeatherError, match="between -90 and 90"):
        wx.fetch_daily(95, 0)


@pytest.mark.parametrize("failure, message", [
    (urllib.error.HTTPError("u", 429, "Too Many Requests", None, None), "busy"),
    (urllib.error.HTTPError("u", 500, "Server Error", None, None), "error .500."),
    (urllib.error.URLError("no route"), "could not be reached"),
    (TimeoutError(), "could not be reached"),
])
def test_network_failures_become_messages_for_the_user(monkeypatch, failure, message):
    def urlopen(request, timeout):
        raise failure

    monkeypatch.setattr(wx.urllib.request, "urlopen", urlopen)
    with pytest.raises(wx.WeatherError, match=message):
        wx.fetch_daily(47.9, 1.9)


def test_refusals_and_unreadable_answers(monkeypatch):
    answers = iter([b'{"error": true, "reason": "Daily API request limit exceeded."}', b"<html>not json</html>", b"[1, 2]"])
    monkeypatch.setattr(wx.urllib.request, "urlopen", lambda request, timeout: Reply(next(answers)))
    with pytest.raises(wx.WeatherError, match="refused the request: Daily API request limit exceeded."):
        wx.fetch_daily(47.9, 1.9)
    with pytest.raises(wx.WeatherError, match="could not be read"):
        wx.fetch_daily(47.9, 1.9)
    with pytest.raises(wx.WeatherError, match="refused the request"):
        wx.find_place("Orléans")


def test_a_refused_long_look_back_is_asked_again_shorter(monkeypatch):
    seen = []

    def urlopen(request, timeout):
        seen.append(request.full_url)
        if f"past_days={wx.PAST_DAYS}" in request.full_url:
            return Reply(b'{"error": true, "reason": "Past days is invalid."}')
        data, _ = payload(days=wx.SHORT_PAST_DAYS + wx.FORECAST_DAYS)
        return Reply(json.dumps(data).encode())

    monkeypatch.setattr(wx.urllib.request, "urlopen", urlopen)
    t = wx.fetch_daily(47.9, 1.9)
    assert len(seen) == 2 and f"past_days={wx.SHORT_PAST_DAYS}" in seen[1]
    assert len(t) == wx.SHORT_PAST_DAYS + wx.FORECAST_DAYS and t.attrs["today"] == t.index[wx.SHORT_PAST_DAYS]
