"""Tests for runoffwatch.weather: reading the weather service's answers. No test touches the network."""

from __future__ import annotations

import io
import json
import urllib.error

import pandas as pd
import pytest

from runoffwatch import weather as wx


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """A service that is down for a moment is asked again after a pause; tests do not wait."""
    pauses = []
    monkeypatch.setattr(wx, "_sleep", pauses.append)
    return pauses


def payload(days=10, past=6, rain=None, temp=None, start="2026-03-01"):
    time = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=days)]
    return {"latitude": 47.89, "longitude": 1.89, "elevation": 110.0, "timezone": "Europe/Paris",
            "daily": {"time": time, "precipitation_sum": rain if rain is not None else [float(i % 3) for i in range(days)],
                      "temperature_2m_mean": temp if temp is not None else [5.0 + i for i in range(days)]}}, past


def test_parse_daily_makes_a_daily_table_and_knows_today():
    data, past = payload()
    t = wx.parse_daily(data, past, min_past_days=6)
    assert list(t.columns) == ["rain_mm", "temp_c"] and len(t) == 10 and t.index.name == "date"
    assert t.index[0] == pd.Timestamp("2026-03-01") and t.attrs["today"] == pd.Timestamp("2026-03-07")
    assert t["rain_mm"].tolist()[:4] == [0.0, 1.0, 2.0, 0.0] and t["temp_c"].iloc[-1] == 14.0
    assert t.attrs["days_without_rain"] == []
    data, past = payload(rain=[-0.1] + [1.0] * 9)
    assert wx.parse_daily(data, past, min_past_days=6)["rain_mm"].min() == 0.0      # no negative rain


def test_parse_daily_ends_the_forecast_at_the_first_incomplete_day():
    data, past = payload(rain=[0, 1, 2, 0, 1, 2, 0, 1, None, None], temp=[5.0] * 9 + [None])
    t = wx.parse_daily(data, past, min_past_days=6)
    assert len(t) == 8 and t.index[-1] == pd.Timestamp("2026-03-08")          # the two unfinished days are gone
    data, past = payload(days=12, rain=[0, 1, 2, 0, 1, 2, 0, 1, None, 3, 4, 5])
    assert wx.parse_daily(data, past, min_past_days=6).index[-1] == pd.Timestamp("2026-03-08")   # nothing after a hole
    data, past = payload(rain=[0, 1, 2, 0, 1, 2] + [None] * 4)                # nothing from today on
    with pytest.raises(wx.WeatherError, match="no forecast for today"):
        wx.parse_daily(data, past, min_past_days=6)
    data, past = payload(days=6, past=6)
    with pytest.raises(wx.WeatherError, match="no forecast days"):
        wx.parse_daily(data, past)
    for bad in ({}, {"daily": {"time": ["2026-03-01"]}}, None, {"daily": None}):
        with pytest.raises(wx.WeatherError, match="without daily rain and temperature"):
            wx.parse_daily(bad, 0)


def test_parse_daily_bridges_short_holes_in_the_past_and_says_which_days():
    """What the live service did on the first try: some past days had no value."""
    rain = [1.0] * 40
    temp = [float(i) for i in range(40)]
    rain[10] = rain[11] = None               # two days without rain: counted as dry, and reported
    temp[20] = None                          # one day without temperature: drawn between its neighbours
    rain[25], temp[25] = None, None          # one day without anything
    data, past = payload(days=40, past=34, rain=rain, temp=temp)
    t = wx.parse_daily(data, past)
    assert len(t) == 40 and not t.isna().any().any()
    assert t.attrs["days_without_rain"] == [pd.Timestamp("2026-03-11"), pd.Timestamp("2026-03-12"), pd.Timestamp("2026-03-26")]
    assert t["rain_mm"].iloc[[10, 11, 25]].tolist() == [0.0, 0.0, 0.0] and t["rain_mm"].iloc[12] == 1.0
    assert t["temp_c"].iloc[20] == 20.0 and t["temp_c"].iloc[25] == 25.0
    assert t.attrs["today"] == pd.Timestamp("2026-04-04")


def test_parse_daily_starts_after_a_long_hole_and_needs_enough_past_days():
    rain = [None] * 8 + [1.0] * 42           # the service has nothing for the first eight days
    data, past = payload(days=50, past=44, rain=rain)
    t = wx.parse_daily(data, past)
    assert t.index[0] == pd.Timestamp("2026-03-09") and len(t) == 42 and t.attrs["days_without_rain"] == []
    rain = [1.0] * 20 + [None] * 5 + [1.0] * 25          # a hole of five days in the middle: too long to bridge
    data, past = payload(days=50, past=44, rain=rain)
    with pytest.raises(wx.WeatherError, match=r"only 19 complete days before today .* \(5 of 44 past days lack rain or temperature\); 30 are needed"):
        wx.parse_daily(data, past)
    assert len(wx.parse_daily(data, past, min_past_days=19)) == 25                     # with less asked for, it is enough
    days = pd.date_range("2026-03-01", periods=12).delete(4).strftime("%Y-%m-%d").tolist()
    with pytest.raises(wx.WeatherError, match="calendar days are missing"):
        wx.parse_daily({"daily": {"time": days, "precipitation_sum": [0.0] * 11, "temperature_2m_mean": [5.0] * 11}}, 6)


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


def test_a_service_that_is_down_for_a_moment_is_asked_again(monkeypatch, no_waiting):
    data, _ = payload(days=wx.PAST_DAYS + wx.FORECAST_DAYS)
    answers = [urllib.error.HTTPError("u", 503, "Service Unavailable", None, None), urllib.error.URLError("reset"),
               Reply(json.dumps(data).encode())]

    def urlopen(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(wx.urllib.request, "urlopen", urlopen)
    assert len(wx.fetch_daily(47.9, 1.9)) == wx.PAST_DAYS + wx.FORECAST_DAYS         # the third try answers
    assert no_waiting == list(wx.RETRY_PAUSES) and answers == []
    # still down after every try: a message that says whose side it is on
    monkeypatch.setattr(wx.urllib.request, "urlopen",
                        lambda request, timeout: (_ for _ in ()).throw(urllib.error.HTTPError("u", 503, "x", None, None)))
    with pytest.raises(wx.WeatherError, match=r"not available right now \(error 503\). That is on the service's side"):
        wx.fetch_daily(47.9, 1.9)
    # an error that asking again cannot cure is not asked again
    no_waiting.clear()
    monkeypatch.setattr(wx.urllib.request, "urlopen",
                        lambda request, timeout: (_ for _ in ()).throw(urllib.error.HTTPError("u", 429, "x", None, None)))
    with pytest.raises(wx.WeatherError, match="busy"):
        wx.fetch_daily(47.9, 1.9)
    assert no_waiting == []


def test_a_fetched_table_can_be_kept_and_read_again(tmp_path):
    data, past = payload(days=40, past=34, rain=[None, None] + [1.5] * 38)
    data["daily"]["precipitation_sum"][2] = 1.5
    table = wx.parse_daily(data, past, min_past_days=10)
    table.attrs.update({"grid_latitude": 47.89, "grid_longitude": 1.89, "elevation_m": 110.0, "timezone": "Europe/Paris"})
    table.attrs["days_without_rain"] = [pd.Timestamp("2026-03-10")]
    file = tmp_path / "store" / "47.90_1.90.json"
    wx.save_table(table, file, pd.Timestamp("2026-04-04 15:57", tz="UTC"))
    again, fetched = wx.load_table(file)
    pd.testing.assert_frame_equal(again, table, check_freq=False)
    assert again.attrs == table.attrs and fetched == pd.Timestamp("2026-04-04 15:57", tz="UTC")
    assert wx.load_table(tmp_path / "nothing.json") is None
    file.write_text('{"fetched": "2026-04-04", "dates": ["2026-0')              # half-written
    assert wx.load_table(file) is None
    file.write_text('{"fetched": "2026-04-04", "today": "2027-01-01", "dates": ["2026-03-01"], "rain_mm": [1], "temp_c": [2]}')
    assert wx.load_table(file) is None                                         # today is not in the table


def test_swapped_coordinates_get_a_note():
    notes = []
    assert wx.parse_coordinates("1.90, 47.90", notes) == (1.9, 47.9)           # taken as given ...
    assert len(notes) == 1 and "latitude and longitude swapped?" in notes[0] and "47.90, 1.90" in notes[0]
    for text in ("47.90, 1.90", "-33.5, 151", "40.7, -74.0"):                  # in Europe, or not inside it either way
        notes = []
        wx.parse_coordinates(text, notes)
        assert notes == [], text
    place = wx.find_place("1.90, 47.90")[0]
    assert place["latitude"] == 1.9 and "swapped?" in place["notes"][0]


def test_distinct_labels_for_places_with_the_same_name():
    a = {"label": "Saint-Martin, Occitanie, France", "latitude": 43.1, "longitude": 0.3}
    b = {"label": "Saint-Martin, Occitanie, France", "latitude": 44.6, "longitude": 3.9}
    c = {"label": "Saint-Martin, Grand Est, France", "latitude": 48.5, "longitude": 7.0}
    assert wx.distinct_labels([a, b, c]) == ["Saint-Martin, Occitanie, France (43.10, 0.30)",
                                             "Saint-Martin, Occitanie, France (44.60, 3.90)", c["label"]]
    assert wx.distinct_labels([{**a, "admin2": "Gers"}, {**b, "admin2": "Lozère"}, c]) == [
        "Saint-Martin, Occitanie, France (Gers)", "Saint-Martin, Occitanie, France (Lozère)", c["label"]]
    same = wx.distinct_labels([{**a, "admin2": "Gers"}, {**b, "admin2": "Gers"}])          # the district does not help
    assert len(set(same)) == 2 and same[0].endswith("(Gers) (43.10, 0.30)")
    assert wx.distinct_labels([c]) == [c["label"]]


def test_place_search_keeps_the_district(monkeypatch):
    reply = {"results": [{"name": "Saint-Martin", "admin1": "Occitanie", "admin2": "Gers", "country": "France",
                          "latitude": 43.1, "longitude": 0.3, "country_code": "FR"}]}
    monkeypatch.setattr(wx, "_get", lambda url, params, timeout: reply)
    assert wx.find_place("Saint-Martin") == [{"label": "Saint-Martin, Occitanie, France", "latitude": 43.1,
                                             "longitude": 0.3, "country_code": "FR", "admin2": "Gers"}]
