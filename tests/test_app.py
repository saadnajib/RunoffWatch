"""Tests for the Streamlit app (`app.py`, run in-process with AppTest) and its helpers (runoffwatch.appdata)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from runoffwatch import appdata as ad
from runoffwatch import weather as wx

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_formats():
    assert ad.fmt_gha(1234.0) == "1,234 g/ha"
    assert ad.fmt_gha(12.34) == "12.3 g/ha"
    assert ad.fmt_gha(1.234) == "1.23 g/ha"
    assert ad.fmt_gha(0.0042, unit=False) == "0.004"
    assert ad.fmt_gha(None) == "n/a" and ad.fmt_gha(float("nan")) == "n/a"
    assert ad.fmt_pct(0.9166, 0, share=True) == "92%"
    assert ad.fmt_pct(12.345) == "12.3%"
    assert ad.fmt_pct_small(0.0778) == "0.078%" and ad.fmt_pct_small(0.52) == "0.5%"
    assert ad.fmt_pct_small(0.0001) == "less than 0.001%" and ad.fmt_pct_small(0) == "0%"
    assert ad.fmt_int(1553593) == "1,553,593" and ad.fmt_int(None) == "n/a"
    assert ad.rank_labels([1, 1, 3, pd.NA]) == ["1 (tie)", "1 (tie)", "3", "not ranked"]
    assert ad.axis_floor(0.776) == 0.75 and ad.axis_floor(0.9) == 0.9 and ad.axis_floor(-0.2) == 0.0
    assert ad.fmt_r2(0.97993) == "0.98"
    assert ad.fmt_day("2026-03-03") == "Tue 3 Mar 2026"


def test_spraying_text_and_labels(tmp_path):
    assert ad.spraying_text({"day": 1, "month": 3, "rate_kgha": 2.4}) == "sprayed on 1 March with 2.4 kg/ha (2,400 g/ha)"
    assert ad.spraying_text(None) == "spraying not stated"
    assert ad.spraying_text({"day": 1, "month": 13}) == "spraying not stated"
    sub = tmp_path / "autumn"
    assert ad.scenario_label(tmp_path, None, tmp_path) == "Standard run"
    assert ad.scenario_label(sub, {"spraying": {"day": 15, "month": 10, "rate_kgha": 1.2}}, tmp_path) == \
        "Scenario 'autumn': sprayed on 15 October with 1.2 kg/ha (1,200 g/ha)"
    assert ad.half_month("03 Mar 1-15") == "Mar 1-15" and ad.half_month("odd") == "odd"
    assert ad.first_year("training years (2006-2015)") == 2006 and ad.first_year("x") == 9999
    assert ad.season("10 Oct 1-15").startswith("Autumn") and ad.season("02 Feb 16-end").startswith("Spring")


def test_spray_windows_and_limits():
    days = list(range(46, 122)) + list(range(274, 336))
    assert ad.spray_windows(days) == "15 Feb-30 Apr and 1 Oct-30 Nov"
    assert ad.spray_windows([60, 61]) == "1 Mar"
    one = ad.spray_limits({"trained_on": {}})                        # nothing stated: 1 March, the standard dose
    assert "only know **spraying on 1 Mar**" in one and "one dose, **2,400 g/ha**, so the dose is fixed" in one
    text = ad.spray_limits({"trained_on": {"spray_days_seen": days, "doses_kgha": [0.24, 2.4]}})
    assert "240 to 2,400 g/ha" in text and "A dose outside this range cannot be entered" in text
    assert "A spray day outside these windows is still a guess" in text
    assert "scaled in proportion" not in one + text                 # another dose can no longer be entered


def test_trained_doses_and_default_dose():
    assert ad.trained_doses({"trained_on": {"doses_kgha": [2.4, 0.24, 1.2, 1.2]}}) == [0.24, 1.2, 2.4]
    for meta in (None, {}, {"trained_on": {}}, {"trained_on": {"doses_kgha": []}}, {"trained_on": {"doses_kgha": "x"}},
                 {"trained_on": {"doses_kgha": [None, 0, -1]}}):
        assert ad.trained_doses(meta) == [2.4]                      # the key is missing or unusable: the standard dose
    assert ad.default_dose([0.24, 1.2, 2.4]) == 2.4 and ad.default_dose([2.4]) == 2.4
    assert ad.default_dose([0.24, 1.2]) == 1.2 and ad.default_dose([3.0, 4.0]) == 4.0     # 2.4 outside: the highest


def test_read_csv_safely(tmp_path):
    p = tmp_path / "a.csv"
    assert ad.read_csv(p) is None                                   # missing
    p.write_text("")
    assert ad.read_csv(p) is None                                   # empty
    p.write_text("x,y,extra\n1,2,a\n3,4,b\n5,")                     # half-written last line
    df = ad.read_csv(p, required=("x",), numeric=("x", "y"))
    assert list(df["x"]) == [1, 3] and "extra" in df.columns
    assert ad.read_csv(p, required=("z",)) is None                  # missing column
    p.write_bytes(b"\x00\xff\xfe garbage \"unclosed")
    ad.read_csv(p)                                                  # must not raise


def test_read_json_and_dig(tmp_path):
    p = tmp_path / "a.json"
    assert ad.read_json(p) is None
    p.write_text('{"a": {"b": 1}')                                  # half-written
    assert ad.read_json(p) is None
    p.write_text("[1, 2]")
    assert ad.read_json(p) is None
    p.write_text('{"a": {"b": 1}}')
    d = ad.read_json(p)
    assert ad.dig(d, "a", "b") == 1 and ad.dig(d, "a", "c") is None and ad.dig(None, "a", default=3) == 3
    assert ad.mtime(p) is not None and ad.mtime(tmp_path / "nope") is None


def test_find_scenarios(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = Path("docs/results/varied")
    assert ad.find_scenarios(res) == []
    (res / "autumn").mkdir(parents=True)
    (res / "empty").mkdir()
    (res / "autumn" / "france_by_year.csv").write_text("app_year\n1979\n")
    assert ad.find_scenarios(res) == [res / "autumn"]
    (res / "france_by_year.csv").write_text("app_year\n1979\n")
    assert ad.find_scenarios(res) == [res, res / "autumn"]
    # seen from the standard results folder, the folders of the other data sets are not scenarios
    std = Path("docs/results")
    (std / "france_by_year.csv").write_text("app_year\n1979\n")
    (std / "delivered").mkdir()
    (std / "delivered" / "france_by_year.csv").write_text("app_year\n1979\n")
    assert ad.find_scenarios(std) == [std]


def test_model_set(tmp_path):
    assert ad.model_set(tmp_path)["name"] == "standard"
    (tmp_path / "models/varied").mkdir(parents=True)
    (tmp_path / "models/varied/meta.json").write_text("{}")
    s = ad.model_set(tmp_path)
    assert s["name"] == "varied" and s["results"] == tmp_path / "docs/results/varied"


def test_headline_and_template():
    ranked = pd.DataFrame({"spray_date": pd.to_datetime(["2026-03-03", "2026-03-04"]).date,
                           "predicted_loss_gha": [0.5, 3.25]})
    text = ad.headline(ranked, 14)
    assert text.startswith("Lowest predicted loss: spraying on **Tue 3 Mar 2026**: **0.50 g/ha** on the spray day and the 14 days after it.")
    assert "Highest: spraying on **Wed 4 Mar 2026**: **3.25 g/ha**" in text
    tied = pd.concat([ranked.iloc[:1].assign(spray_date=pd.Timestamp("2026-03-02").date()), ranked])
    assert "(and 1 other day with the same loss)" in ad.headline(tied, 14)
    w = pd.DataFrame({"rain_mm": [0.0, 1.5], "temp_c": [3.0, 4.0]},
                     index=pd.date_range("2026-01-01", periods=2, name="date"))
    assert ad.weather_template(w).splitlines() == ["date,rain_mm,temp_c", "2026-01-01,0.0,3.0", "2026-01-02,1.5,4.0"]


def test_high_loss_limit_helpers():
    assert ad.limit_gha(0.1, 2.4) == pytest.approx(2.4) and ad.limit_gha(0.05, 0.24) == pytest.approx(0.12)
    assert ad.limit_text(0.1) == "0.1% of the dose"
    assert ad.limit_text(0.05, 1.2) == "0.05% of the dose (0.60 g/ha)"
    cv = {"alarm_by_share_of_dose": {"0.1": {"precision": 0.9}, "0.05": "broken"}}
    assert ad.alarm_scores(cv, 0.1) == {"precision": 0.9}
    assert ad.alarm_scores(cv, 0.05) is None and ad.alarm_scores(cv, 0.2) is None and ad.alarm_scores(None, 0.1) is None
    assert [ad.flag_text(n) for n in (0, 1, 3, None)] == ["", "1 day above the limit", "3 days above the limit", ""]


def test_season_means_and_short_scenario_name(tmp_path):
    t = pd.DataFrame({"sprayed": ["03 Mar 1-15", "03 Mar 16-end", "10 Oct 1-15", "11 Nov 1-15"],
                      "mean_pct_of_dose_lost": [0.1, 0.2, 0.4, 0.8], "seasons": [300, 100, 50, 50]})
    m = ad.season_means(t)
    assert m["Spring (Feb-Apr)"] == pytest.approx({"mean": 0.125, "low": 0.1, "high": 0.2})     # weighted by seasons
    assert m["Autumn (Oct-Nov)"] == pytest.approx({"mean": 0.6, "low": 0.4, "high": 0.8})
    assert ad.season_means(t.drop(columns="seasons"))["Spring (Feb-Apr)"]["mean"] == pytest.approx(0.15)
    assert ad.scenario_short({"spraying": {"day": 15, "month": 10}}, tmp_path / "autumn") == "Spraying on 15 October"
    assert ad.scenario_short(None, tmp_path / "autumn") == "Scenario 'autumn'"


def risk_table() -> pd.DataFrame:
    """A small risk table in the file format: two limits, all sprayings and spring, every class."""
    rows = []
    for limit, shift in ((0.1, 0), (0.5, -30)):
        for sprayed, extra in (("all", 0), ("spring (Feb-Apr)", -10)):
            for i, time in enumerate(ad.RISK_TIME):
                for j, rain in enumerate(ad.RISK_RAIN):
                    days = 150 if (time, rain) == ("after 16 weeks", "50+") else 1000          # one cell with too few rain days
                    chance = max(0, min(100, 25 * j - 15 * i + shift + extra))
                    rows.append({"limit_pct": limit, "sprayed": sprayed, "since_spraying": time, "rain_today_mm": rain,
                                 "rain_days": days, "high_loss_days": days * chance // 100})
    return pd.DataFrame(rows)


def spray_table(rows) -> pd.DataFrame:
    """Rows of `compare_spray_days`: (day in March 2026, loss g/ha, high-loss days, loss on the worst day, ranked?)."""
    return pd.DataFrame([{"spray_date": pd.Timestamp(2026, 3, d).date(), "predicted_loss_gha": loss,
                          "loss_pct_of_dose": 100 * loss / 2400, "high_loss_days": high, "worst_day_loss_gha": worst,
                          "rank": 1 if ranked else pd.NA} for d, loss, high, worst, ranked in rows])


def test_in_spray_season():
    meta = {"trained_on": {"spray_days_seen": list(range(46, 122)) + list(range(274, 336))}}     # 15 Feb-30 Apr, Oct-Nov
    days = ["2026-02-01", "2026-02-10", "2026-03-15", "2026-05-10", "2026-05-12", "2026-07-01", "2026-12-11", "2026-12-20"]
    assert ad.in_spray_season(days, meta) == [False, True, True, True, False, False, True, False]   # ten days of slack
    assert ad.in_spray_season(["2026-01-31", "2026-03-01", "2026-04-30", "2026-05-01"], {"trained_on": {}}) == [
        False, True, True, False]                                    # models that only know 1 March: February to April
    assert ad.in_spray_season([], meta) == []


def test_day_statuses_and_farmer_answer():
    limit = 2.4                                                      # 0.1 % of 2.4 kg/ha, in g/ha
    t = spray_table([(6, 9.0, 2, 5.0, True), (7, 1.5, 0, 1.3, True), (8, 0.8, 0, 0.5, True), (9, 0.2, 0, 0.1, True),
                     (10, 0.1, 0, 0.1, False)])
    st = ad.day_statuses(t, limit)
    assert st == ["Avoid", "Caution", "OK", "OK", "No forecast"]     # 1.3 g/ha reaches half the limit, 0.5 does not
    assert ad.day_statuses(t, limit, in_season=[True, True, False, True, True])[2] == "Outside season"
    a = ad.farmer_answer(t, st, 7, today="2026-03-07")
    assert a["kind"] == "wait"                                       # the first day checked is not a good one
    assert "Wait: the first good day is tomorrow (Sun 8 Mar 2026)." in a["text"]       # the earliest OK day comes first ...
    assert "If you spray tomorrow (Sun 8 Mar 2026), the expected loss on the spray day and the 7 days after it is 0.80 g/ha" \
        in a["text"]
    assert "lowest loss is expected if you spray on Mon 9 Mar 2026" in a["text"]      # ... the best one second
    plain = ad.farmer_answer(t, st, 7)["text"]                       # looking back: plain dates only
    assert "today" not in plain and "tomorrow" not in plain and "first good day is Sun 8 Mar 2026" in plain
    only = spray_table([(8, 0.8, 0, 0.5, True)])
    b = ad.farmer_answer(only, ["OK"], 7, today="2026-03-08")
    assert b["kind"] == "ok" and "lowest loss" not in b["text"]
    assert "You can spray today (Sun 8 Mar 2026)." in b["text"]
    # a loss that rounds to zero is not called "0.00 g/ha (0% of the dose)": nobody can promise exactly nothing
    for g in (0.0, 0.0004):
        zero = ad.farmer_answer(spray_table([(8, g, 0, g, True)]).assign(loss_pct_of_dose=0.0), ["OK"], 7)["text"]
        assert "the expected loss is practically none (less than 0.001 g/ha), and no day reaches" in zero
        assert "On the spray day and the 7 days after it the expected loss" in zero
        assert "0%" not in zero and "0.00 g/ha" not in zero
    small = ad.farmer_answer(spray_table([(8, 0.006, 0, 0.004, True)]).assign(loss_pct_of_dose=0.0), ["OK"], 7)["text"]
    assert "0.006 g/ha (less than 0.001% of the dose)" in small
    c = ad.farmer_answer(t.iloc[:2], st[:2], 7)
    assert c["kind"] == "caution" and "No clearly safe day among the 2 days checked" in c["text"]
    assert "least risky is to spray on Sat 7 Mar 2026" in c["text"]
    v = ad.farmer_answer(t.iloc[:1], st[:1], 5)
    assert v["kind"] == "avoid" and "Wait if you can." in v["text"]
    assert "a high-loss day comes on the spray day and the 5 days after it" in v["text"]
    assert ad.farmer_answer(t.iloc[4:], st[4:], 7)["kind"] == "none"


def test_a_day_with_rain_on_it_is_never_offered_for_spraying():
    """Seen with live weather: by the numbers alone, a day with 23 mm of rain was "the least bad day to spray"."""
    limit = 2.4
    t = spray_table([(20, 9.0, 2, 5.0, True), (21, 7.0, 1, 4.0, True), (22, 4.5, 1, 3.0, True)])
    rain = [0.0, 2.9, 23.0]                                          # the lowest loss is on the day it pours
    st = ad.day_statuses(t, limit, rain_on_day=rain)
    assert st == ["Avoid", "Avoid", "Avoid"]
    a = ad.farmer_answer(t, st, 7, rain_on_day=rain)
    assert a["kind"] == "avoid" and "least bad is to spray on Sat 21 Mar 2026" in a["text"]      # not the 22nd
    assert "or it rains 5 mm or more on the day itself (1 of them)" in a["text"]
    assert "least bad is to spray on Sun 22 Mar 2026" in ad.farmer_answer(t, st, 7)["text"]      # without rain values: as before
    # a day that would be fine by its loss is not offered either when it rains on it
    fine = spray_table([(20, 0.2, 0, 0.1, True), (21, 0.1, 0, 0.1, True)])
    st = ad.day_statuses(fine, limit, rain_on_day=[1.0, 6.0])
    assert st == ["OK", "Avoid"]
    assert "You can spray on Fri 20 Mar 2026." in ad.farmer_answer(fine, st, 7, rain_on_day=[1.0, 6.0])["text"]
    # rain on every day: no day is named
    st = ad.day_statuses(t, limit, rain_on_day=[8.0, 9.0, 23.0])
    w = ad.farmer_answer(t, st, 7, rain_on_day=[8.0, 9.0, 23.0])
    assert w["kind"] == "avoid" and w["text"].startswith("**Wait.**") and "No day can be named as the least bad." in w["text"]
    assert ad.rainy_spray_days([4.9, 5.0, None]) == [False, True, False] and ad.rainy_spray_days(None, t) == [False] * 3


def test_wait_says_why_the_earlier_days_are_not_good():
    """A "Wait" names the reasons of the earlier days: rain on the spray day, outside the season, near the limit."""
    limit = 2.4
    t = spray_table([(6, 0.1, 0, 0.1, True), (7, 0.1, 0, 0.1, True), (8, 1.5, 0, 1.3, True), (9, 0.2, 0, 0.1, True)])
    rain = [8.0, 0.0, 0.0, 0.0]
    st = ad.day_statuses(t, limit, in_season=[True, False, True, True], rain_on_day=rain)
    assert st == ["Avoid", "Outside season", "Caution", "OK"]
    a = ad.farmer_answer(t, st, 7, today="2026-03-06", rain_on_day=rain)
    assert a["kind"] == "wait" and "near or above the high-loss limit. If" not in a["text"]     # not the old fixed reason
    assert ("Not earlier: it rains 5 mm or more on the spray day (today); outside the spray season the models know "
            "(tomorrow); a day near or above the high-loss limit follows (Sun 8 Mar)." in a["text"])
    # only rain on the first day: only that is said
    one = spray_table([(10, 0.0, 0, 0.0, True), (11, 0.0, 0, 0.0, True)])
    st = ad.day_statuses(one, limit, rain_on_day=[6.0, 0.0])
    text = ad.farmer_answer(one, st, 7, today="2026-03-10", rain_on_day=[6.0, 0.0])["text"]
    assert "**Wait: the first good day is tomorrow (Wed 11 Mar 2026).** Not earlier: it rains 5 mm or more on the " \
           "spray day (today). If you spray" in text and "limit follows" not in text and "season" not in text
    # the season starts after a few days: a run of days is named by its ends
    run = spray_table([(d, 0.0, 0, 0.0, True) for d in range(1, 8)])
    st = ad.day_statuses(run, limit, in_season=[False] * 5 + [True] * 2)
    text = ad.farmer_answer(run, st, 7)["text"]
    assert "Not earlier: outside the spray season the models know (Sun 1 Mar to Thu 5 Mar)." in text


def test_season_hint_only_offers_days_that_can_be_reached():
    meta = {"trained_on": {"spray_days_seen": list(range(46, 122)) + list(range(274, 336))}}   # 15 Feb-30 Apr, Oct-Nov
    # 21 July, the weather goes back to 20 May: no first day that can be chosen brings a day of the season
    hint = ad.season_hint("2026-07-21", "2026-05-20", "2026-07-21", meta)
    assert hint.startswith("The next spray season the models know starts on Mon 21 Sep 2026.")       # 1 Oct less 10 days
    assert "earlier first day" not in hint
    # 20 May, the weather goes back to 10 April: an earlier first day lies in the season (up to 10 May with the margin)
    hint = ad.season_hint("2026-05-20", "2026-04-10", "2026-05-20", meta)
    assert hint == "To try the tool, open \"Settings\" and choose an earlier first day, for example Mon 11 May 2026."
    # looking back from the summer while today is in September: a later first day helps
    hint = ad.season_hint("2026-08-01", "2026-07-01", "2026-09-20", meta)
    assert hint == "To try the tool, open \"Settings\" and choose a later first day, for example Sun 20 Sep 2026."
    assert ad.next_season_day("2026-12-20", meta) == pd.Timestamp("2027-02-05")       # 15 Feb less 10 days
    assert ad.next_season_day("2026-03-01", meta) == pd.Timestamp("2026-03-01")


def test_place_notes_and_the_real_date():
    assert ad.place_notes({"label": "Orléans", "latitude": 47.9, "longitude": 1.9, "country_code": "FR"}) == []
    assert ad.place_notes({"label": "47.90, 1.90", "latitude": 47.9, "longitude": 1.9, "country_code": None}) == []
    for place in ({"latitude": 52.5, "longitude": 13.4, "country_code": "DE"},      # Berlin
                  {"latitude": 50.85, "longitude": 4.35, "country_code": "BE"},     # Brussels: inside the box, not France
                  {"latitude": 40.4, "longitude": -3.7, "country_code": None}):     # typed coordinates in Spain
        notes = ad.place_notes(place)
        assert len(notes) == 1 and "The models were trained on French fields only" in notes[0], place
    swapped = ad.place_notes({"latitude": 1.9, "longitude": 47.9, "country_code": None,
                              "notes": ["latitude and longitude swapped?"]})
    assert swapped[0] == "latitude and longitude swapped?" and "French fields" in swapped[1]
    today = ad.real_today()
    assert today == today.normalize() and today.tzinfo is None
    assert ad.real_today("Europe/Paris").tzinfo is None and ad.real_today("Nowhere/Nothing").tzinfo is None


def test_risk_grid_and_rule_of_thumb():
    t = risk_table()
    assert ad.sprayed_options(t) == {"All sprayings": "all", "Spring (Feb-Apr)": "spring (Feb-Apr)"}
    assert list(ad.sprayed_options(t.assign(sprayed=["autumn (Oct-Nov)", "all", "spring (Feb-Apr)"] * (len(t) // 3)))) == [
        "All sprayings", "Spring (Feb-Apr)", "Autumn (Oct-Nov)"]
    g = ad.risk_grid(t, 0.1, "all")
    assert len(g) == 36 and list(dict.fromkeys(g["time"]))[0] == "Week 1" and list(dict.fromkeys(g["rain"]))[-1] == "50+ mm"
    assert ad.risk_chance(g, "week 1", "20-30") == 75 and ad.risk_chance(g, "week 2", "20-30") == 60
    assert g.loc[(g.since_spraying == "week 1") & (g.rain_today_mm == "20-30"), "label"].item() == "75%"
    few = g[(g.since_spraying == "after 16 weeks") & (g.rain_today_mm == "50+")].iloc[0]
    assert few["label"] == "too few" and few["chance"] != few["chance"]              # fewer than 200 rain days: not shown
    assert ad.risk_chance(g, "after 16 weeks", "50+") is None and ad.risk_chance(g, "week 9", "50+") is None
    # week 1: 0, 25, 50, 75 ...; week 2: 0, 10, 35, 60 ... -> both reach 50 % from the class 20-30 mm
    assert ad.rule_of_thumb(g) == 20
    assert ad.rule_of_thumb(ad.risk_grid(t, 0.5, "spring (Feb-Apr)")) == 50          # stricter limit: only the heaviest rain
    assert ad.rule_of_thumb(g, level=101) is None
    assert ad.risk_grid(t, 0.2, "all").empty and ad.risk_grid(t, 0.1, "autumn (Oct-Nov)").empty
    assert g.attrs["ends_after_a_year"] is False and list(dict.fromkeys(g["time"]))[-1] == "After 16 weeks"


def test_risk_grid_reads_an_old_table_whose_last_row_ends_after_a_year():
    """Tables written before 8 Dec 2026 call the last row 'later' and stop 366 days after spraying: still shown,
    under a name that says where it ends, and marked so that the caption can say days are missing."""
    old = risk_table().replace({"since_spraying": {"after 16 weeks": "later"}})
    g = ad.risk_grid(old, 0.1, "all")
    assert len(g) == 36 and g.attrs["ends_after_a_year"] is True
    assert list(dict.fromkeys(g["time"]))[-1] == "Weeks 17-52"
    assert ad.risk_chance(g, "after 16 weeks", "1-5") == ad.risk_chance(ad.risk_grid(risk_table(), 0.1, "all"), "after 16 weeks", "1-5")


# --------------------------------------------------------------------------- #
# The app itself (in-process, no browser)
# --------------------------------------------------------------------------- #
def fake_weather(start: str = "2026-01-01") -> pd.DataFrame:
    """What the weather service would send: 92 past days, today and 15 forecast days (made up, no network)."""
    from runoffwatch.whatif import example_weather
    w = example_weather(start=start, days=wx.PAST_DAYS + wx.FORECAST_DAYS)[["rain_mm", "temp_c"]]
    w.attrs.update({"today": w.index[wx.PAST_DAYS], "grid_latitude": 47.89, "grid_longitude": 1.89,
                    "elevation_m": 110.0, "timezone": "Europe/Paris"})
    return w


@pytest.fixture(autouse=True)
def no_network(monkeypatch, tmp_path_factory):
    """The app's first tab asks a weather service. Tests never do: they get a made-up answer.

    `calls` collects what the app asked for; a test can swap `find` and `fetch` for other answers."""
    calls = {"find": [], "fetch": [],
             "find_answer": lambda name: [{"label": "Orléans, Centre-Val de Loire, France", "latitude": 47.90248,
                                           "longitude": 1.90407, "country_code": "FR"}],
             "fetch_answer": lambda lat, lon: fake_weather()}

    def find(name, *a, **k):
        calls["find"].append(name)
        return calls["find_answer"](name)

    def fetch(lat, lon, *a, **k):
        calls["fetch"].append((lat, lon))
        return calls["fetch_answer"](lat, lon)

    monkeypatch.setattr(wx, "find_place", find)
    monkeypatch.setattr(wx, "fetch_daily", fetch)
    # the app keeps every fetched weather table on disk; in tests that is a folder of its own, not the repository
    monkeypatch.setenv("RUNOFFWATCH_WEATHER_STORE", str(tmp_path_factory.mktemp("weather_store")))
    try:
        import streamlit as st
        st.cache_data.clear()                        # the app keeps the weather for an hour
    except ImportError:
        pass
    return calls


def run_app(cwd: Path, monkeypatch):
    """Run app.py in-process with `cwd` as the working directory (skipped without streamlit)."""
    pytest.importorskip("streamlit")
    pytest.importorskip("lightgbm")
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_data.clear()                            # the app keeps places and weather; every start asks afresh
    monkeypatch.chdir(cwd)
    at = AppTest.from_file(APP, default_timeout=120)
    return at.run()


def by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def texts(at) -> str:
    parts = ([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
             + [x.value for x in at.success] + [x.value for x in at.warning])
    return "\n".join(str(p) for p in parts)


def errors(at) -> list[str]:
    return [str(e.value) for e in at.error]


needs_models = pytest.mark.skipif(not (ROOT / "models/meta.json").exists(), reason="no trained models in the repo")


@needs_models
def test_app_with_repo_files(monkeypatch):
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["Should I spray?", "Pick a spray day", "Risk calendar", "Is the copy right?",
                                         "Spring or autumn?", "45 years of weather", "About"]
    body = texts(at)
    assert "Project task: 4, the spray-day advisor." in body        # every tab names its project task
    assert "1 g/ha or more" not in body                             # the limit is a share of the dose now
    assert ad.FOCUS_LIMIT_NOTE in body                              # About: why 0.1 % is a notable day
    if not errors(at):                               # models loaded (they may be mid-rewrite)
        assert "Lowest predicted loss: spraying on" in body
        assert ad.CAUTION in body
        assert "a day is flagged from 2.40 g/ha lost in one day" in body      # 0.1 % of 2,400 g/ha
        # the high-loss limit is shown in two tabs; changing one changes the other and the scores shown
        cards = {m.label: m.value for m in at.metric}
        limit = {s.key: s for s in at.select_slider if s.key}
        limit["limit_advisor"].set_value(0.5).run()
        assert not at.exception
        assert at.session_state["limit_quality"] == 0.5 and at.session_state["limit_risk"] == 0.5
        assert "a day is flagged from 12.0 g/ha lost in one day" in texts(at)
        after = {m.label: m.value for m in at.metric}
        if "High-loss days in the test" in cards:
            assert after["High-loss days in the test"] != cards["High-loss days in the test"]
            assert after["Pesticide loss"] == cards["Pesticide loss"]         # amounts do not depend on the limit
        {s.key: s for s in at.select_slider if s.key}["limit_quality"].set_value(0.1).run()
        assert at.session_state["limit_advisor"] == 0.1 and at.session_state["limit_risk"] == 0.1
    # change inputs and run again
    by_label(at.slider, "Slope (%)").set_value(8.0).run()
    assert not at.exception
    if not errors(at):
        slider = {s.label: s for s in at.slider}
        slider["Number of candidate days"].set_value(14).run()
        by_label(at.date_input, "First day you could spray").set_value(pd.Timestamp("2026-03-20").date()).run()   # late
        assert not at.exception
        assert any("not ranked" in str(w.value) for w in at.warning)     # windows past the end of the weather
        day = next(s for s in at.selectbox if s.label == "Spray day to look at")
        day.set_value(day.options[-1]).run()
        assert not at.exception
    at.radio[0].set_value("Upload my own CSV").run()
    assert not at.exception
    assert "Upload a file to continue" in texts(at)


def dose_box(at, key="dose_advisor"):
    return next(n for n in at.number_input if n.key == key)


@needs_models
def test_dose_box_has_the_trained_range(monkeypatch):
    """The dose can only be set inside the doses the loaded models were trained on."""
    doses = ad.trained_doses(json.loads((ROOT / ad.model_set(ROOT)["models"] / "meta.json").read_text()))
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    if errors(at):                                   # models mid-rewrite
        return
    box = dose_box(at)
    assert (box.min, box.max) == (doses[0], doses[-1])
    assert box.value == ad.default_dose(doses) and box.step == 0.01 and not box.disabled
    assert f"The models were trained on doses from {doses[0]:g} to {doses[-1]:g} kg/ha." in texts(at)
    if len(doses) > 1:
        box.set_value(doses[0]).run()                # the lowest trained dose can be reached exactly
        assert not at.exception
        assert not any("outside the doses" in str(w.value) for w in at.warning)
        assert f"You spray {1000 * doses[0]:,.0f} g/ha" in texts(at)


@needs_models
@pytest.mark.parametrize("doses, value, disabled", [([1.2], 1.2, True), ([0.24, 1.2], 1.2, False), (None, 2.4, True)])
def test_dose_box_follows_the_meta_file(tmp_path, monkeypatch, doses, value, disabled):
    """One trained dose: the box is fixed at it. Standard dose outside the range: the highest trained dose.
    No doses stated in the meta file: treated as the standard dose only."""
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("delivered", "lstm.pt"))
    path = tmp_path / ad.model_set(tmp_path)["models"].relative_to(tmp_path) / "meta.json"
    meta = json.loads(path.read_text())
    if doses is None:
        meta["trained_on"].pop("doses_kgha", None)
    else:
        meta["trained_on"]["doses_kgha"] = doses
    path.write_text(json.dumps(meta))
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert not errors(at)
    box = dose_box(at)
    assert box.value == value and box.disabled is disabled
    body = texts(at)
    assert "Lowest predicted loss: spraying on" in body
    if disabled:
        assert f"Fixed: the models were trained on one dose only ({value:g} kg/ha)." in body
        assert f"You spray {1000 * value:,.0f} g/ha" in body
    else:
        assert (box.min, box.max) == (doses[0], doses[-1])


@needs_models
def test_farmer_tab_gives_an_answer_from_fetched_weather(monkeypatch, no_network):
    """Place in, answer out: the app looks up the place, gets the weather itself and names a spray day."""
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    if errors(at):                                   # models mid-rewrite
        return
    assert no_network["find"] == ["Orléans"] and no_network["fetch"] == [(47.9, 1.9)]      # coordinates rounded to 0.01
    body = texts(at)
    assert "Should I spray, and on which day?" in body
    answers = [str(x.value) for x in [*at.success, *at.warning, *at.error]]
    assert any(a.startswith(("**You can spray", "**Wait: the first good day", "**No clearly safe day", "**Wait if you can"))
               for a in answers), answers
    assert "Weather data by Open-Meteo.com" in body and "Place: Orléans, Centre-Val de Loire, France" in body
    assert "not advice for a real spraying decision" in body
    assert "Looking back" not in body
    # an earlier first day: what would have happened, said plainly
    start = by_label(at.date_input, "First day to check")
    assert start.value == pd.Timestamp("2026-04-03").date()                              # today in the made-up weather
    start.set_value(pd.Timestamp("2026-03-06").date()).run()
    assert not at.exception
    assert "Looking back from Fri 6 Mar 2026" in texts(at)
    # the limit here is the same setting as in the other tabs; the dose is limited like in the advisor
    {s.key: s for s in at.select_slider if s.key}["limit_farmer"].set_value(0.5).run()
    assert at.session_state["limit_advisor"] == 0.5 and at.session_state["limit_risk"] == 0.5
    box = dose_box(at, "dose_farmer")
    assert (box.min, box.max) == (dose_box(at).min, dose_box(at).max)
    assert no_network["fetch"] == [(47.9, 1.9)]                                          # one request, then kept


@needs_models
def test_farmer_tab_shows_the_kept_weather_when_the_service_is_down(monkeypatch, no_network):
    """A demonstration must not depend on a weather service being up at that minute."""
    monkeypatch.setattr(ad, "real_today", lambda timezone=None: pd.Timestamp("2026-04-03"))   # the kept table is from today
    at = run_app(ROOT, monkeypatch)                  # the service answers: the table is kept on disk
    assert not at.exception, [e.value for e in at.exception]
    if errors(at):                                   # models mid-rewrite
        return
    first = [str(x.value) for x in [*at.success, *at.warning] if str(x.value).startswith(("**You can", "**Wait", "**No clearly"))]
    assert first and "Shown instead" not in texts(at)

    def down(lat, lon):
        raise wx.WeatherError("The weather service is not available right now (error 503).")

    no_network["fetch_answer"] = down
    at = run_app(ROOT, monkeypatch)                  # a new start, the service is down
    assert not at.exception, [e.value for e in at.exception]
    assert not errors(at)
    body = texts(at)
    assert "not available right now (error 503). Shown instead: the weather kept from the last successful request" in body
    assert "Its forecast starts on Fri 3 Apr 2026 and may be out of date." in body
    again = [str(x.value) for x in [*at.success, *at.warning] if str(x.value).startswith(("**You can", "**Wait", "**No clearly"))]
    assert again == first                                     # kept this morning: the same answer as from the service


@needs_models
def test_farmer_tab_says_what_is_wrong_and_the_other_tabs_still_work(monkeypatch, no_network):
    def tabs_fine(at):
        assert not at.exception, [e.value for e in at.exception]
        assert len(at.tabs) == 7 and "Lowest predicted loss: spraying on" in texts(at)   # the advisor tab still answers

    def busy(lat, lon):
        raise wx.WeatherError("The weather service is busy.")

    no_network["fetch_answer"] = busy
    at = run_app(ROOT, monkeypatch)
    tabs_fine(at)
    assert any("The weather service is busy." in e and "Pick a spray day" in e for e in errors(at))

    no_network["find_answer"] = lambda name: []                      # a place nobody knows
    at = run_app(ROOT, monkeypatch)
    tabs_fine(at)
    assert "No place with this name was found." in texts(at) and not errors(at)

    # the service had no rain value for two past days: the answer comes, with a note that they count as dry
    def with_holes(lat, lon):
        w = fake_weather()
        w.attrs["days_without_rain"] = [pd.Timestamp("2026-03-20"), pd.Timestamp("2026-03-21")]
        return w

    no_network["find_answer"] = lambda name: [{"label": "47.90, 1.90", "latitude": 47.9, "longitude": 1.9, "country_code": None}]
    no_network["fetch_answer"] = with_holes
    at = run_app(ROOT, monkeypatch)
    tabs_fine(at)
    assert "no rain value for 2 of the past days (Fri 20 Mar 2026 to Sat 21 Mar 2026)" in texts(at) and not errors(at)

    # midsummer: the models know no spraying then, so there is no answer and a way out is named
    no_network["find_answer"] = lambda name: [{"label": "47.90, 1.90", "latitude": 47.9, "longitude": 1.9, "country_code": None}]
    no_network["fetch_answer"] = lambda lat, lon: fake_weather("2026-04-20")              # today = 21 July 2026
    at = run_app(ROOT, monkeypatch)
    tabs_fine(at)
    # no first day that can be chosen (20 May to 21 July) brings a day of the season: say when the next one starts
    assert any("No answer for this time of year." in e and "The next spray season the models know starts on" in e
               and "choose an earlier first day" not in e for e in errors(at)), errors(at)


def answers(at) -> list[str]:
    return [str(x.value) for x in [*at.success, *at.warning, *at.error] if str(x.value).startswith("**")]


@needs_models
def test_farmer_tab_with_a_kept_forecast_that_is_days_old(monkeypatch, no_network):
    """The service is down and the kept table is from an earlier day: its past forecast days are never offered,
    and from three days on there is no answer at all."""
    monkeypatch.setattr(ad, "real_today", lambda timezone=None: pd.Timestamp("2026-04-03"))
    at = run_app(ROOT, monkeypatch)                  # the service answers: the table (today = 3 Apr) is kept on disk
    assert not at.exception and not errors(at)

    def down(lat, lon):
        raise wx.WeatherError("The weather service is not available right now (error 503).")

    no_network["fetch_answer"] = down
    monkeypatch.setattr(ad, "real_today", lambda timezone=None: pd.Timestamp("2026-04-05"))      # two days later
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    start = by_label(at.date_input, "First day to check")
    assert start.value == pd.Timestamp("2026-04-05").date() and start.max == pd.Timestamp("2026-04-05").date()
    days = list(at.dataframe[0].value["Spray day"])
    assert days[0] == "Sun 5 Apr 2026" and "Fri 3 Apr 2026" not in days and "Sat 4 Apr 2026" not in days
    answer = answers(at)
    assert len(answer) == 1 and "Fri 3 Apr" not in answer[0] and "Sat 4 Apr" not in answer[0]
    body = texts(at)
    assert "Its days before Sun 5 Apr 2026 are past, so the days checked start on Sun 5 Apr 2026." in body
    assert "Yellow: old forecast" in body and "with an old forecast kept from" in body
    # an earlier first day looks back; the days of the old forecast are still not checked
    start.set_value(pd.Timestamp("2026-03-30").date()).run()
    assert not at.exception
    days = list(at.dataframe[0].value["Spray day"])
    assert "Fri 3 Apr 2026" not in days and "Sat 4 Apr 2026" not in days and days[0] == "Mon 30 Mar 2026"
    assert "The days from Fri 3 Apr 2026 to Sat 4 Apr 2026 come from an old forecast" in texts(at)

    monkeypatch.setattr(ad, "real_today", lambda timezone=None: pd.Timestamp("2026-04-06"))      # three days later
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert not any(a.startswith(("**You can", "**Wait", "**No clearly")) for a in answers(at))
    assert any(e.startswith("**The forecast is too old.** The weather service is not available right now (error 503).")
               and "3 days ago" in e and "No spray answer" in e for e in errors(at)), errors(at)


@needs_models
def test_farmer_tab_asks_no_slope_and_says_why(monkeypatch):
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert not any(s.label == "The field is" for s in at.selectbox)
    assert "the models do not respond to slope" in texts(at)
    assert "Days after the spray day to add up" in [s.label for s in at.slider]
    assert "no day from the spray day to 7 days after it loses" in texts(at)


@needs_models
def test_farmer_tab_warns_outside_france_and_about_odd_weather(monkeypatch, no_network):
    no_network["find_answer"] = lambda name: [{"label": "Berlin, Land Berlin, Germany", "latitude": 52.52,
                                               "longitude": 13.41, "country_code": "DE"}]

    def storm(lat, lon):
        w = fake_weather()
        w.loc[w.attrs["today"] + pd.Timedelta(days=2), "rain_mm"] = 150.0
        return w

    no_network["fetch_answer"] = storm
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    warns = [str(w.value) for w in at.warning]
    assert any("The models were trained on French fields only" in w for w in warns), warns
    assert any(w.startswith("Rain of 150 mm on 5 Apr is outside what the models were trained on") for w in warns), warns
    # typed coordinates the wrong way round
    notes = []
    wx.parse_coordinates("1.90, 47.90", notes)                         # what the place search gives for these numbers
    no_network["find_answer"] = lambda name: [{"label": "1.90, 47.90", "latitude": 1.9, "longitude": 47.9,
                                               "country_code": None, "notes": notes}]
    no_network["fetch_answer"] = lambda lat, lon: fake_weather()
    at = run_app(ROOT, monkeypatch)
    assert not at.exception
    warns = [str(w.value) for w in at.warning]
    assert any("latitude and longitude swapped?" in w for w in warns) and any("French fields" in w for w in warns)


@needs_models
def test_farmer_tab_tells_apart_places_with_the_same_label(monkeypatch, no_network):
    no_network["find_answer"] = lambda name: [
        {"label": "Saint-Martin, Occitanie, France", "latitude": 43.10, "longitude": 0.30, "country_code": "FR"},
        {"label": "Saint-Martin, Occitanie, France", "latitude": 44.60, "longitude": 3.90, "country_code": "FR",
         "admin2": "Lozère"}]
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    box = by_label(at.selectbox, "Which place?")
    assert box.options == ["Saint-Martin, Occitanie, France", "Saint-Martin, Occitanie, France (Lozère)"]
    box.select_index(1).run()
    assert not at.exception, [e.value for e in at.exception]
    assert no_network["fetch"][-1] == (44.6, 3.9)                    # the second place, not the first of that name
    assert "Place: Saint-Martin, Occitanie, France (" in texts(at)


@needs_models
def test_risk_calendar_tab(monkeypatch):
    """The risk calendar shows PRZM's own counts for the chosen limit and spray season."""
    res = ROOT / ad.model_set(ROOT)["results"]
    if not (res / "risk_by_rain_and_time_share_of_dose.csv").is_file():
        pytest.skip("no risk table in this checkout")
    table = pd.read_csv(res / "risk_by_rain_and_time_share_of_dose.csv")
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    body = texts(at)
    assert "How much rain after spraying is dangerous?" in body and "Rule of thumb:" in body
    cards = {m.label: m.value for m in at.metric}
    want = ad.risk_chance(ad.risk_grid(table, 0.1, "all"), "week 1", "20-30")
    assert cards["Rain of 20-30 mm in week 1"] == f"{want:.0f}%"
    seasons = next((r for r in at.radio if r.label == "Field sprayed in"), None)
    if seasons is not None:                           # the varied models know spring and autumn spraying
        assert seasons.options[0] == "All sprayings"
        seasons.set_value(seasons.options[-1]).run()
        assert not at.exception
        other = ad.risk_chance(ad.risk_grid(table, 0.1, ad.sprayed_options(table)[seasons.options[-1]]), "week 1", "20-30")
        assert {m.label: m.value for m in at.metric}["Rain of 20-30 mm in week 1"] == f"{other:.0f}%"
    {s.key: s for s in at.select_slider if s.key}["limit_risk"].set_value(0.5).run()        # the limit moves in all tabs
    assert not at.exception
    assert at.session_state["limit_advisor"] == 0.5 and at.session_state["limit_quality"] == 0.5


@needs_models
def test_app_without_results(tmp_path, monkeypatch):
    """Only the models are there: every tab shows a note, nothing fails."""
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("delivered", "lstm.pt"))
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    body = texts(at)
    assert "Not available yet" in body
    if not errors(at):
        assert "Lowest predicted loss: spraying on" in body


@needs_models
def test_app_with_broken_results(tmp_path, monkeypatch):
    """Half-written and odd result files (as while the training job rewrites them)."""
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("delivered", "lstm.pt"))
    res = tmp_path / ad.model_set(tmp_path)["results"].relative_to(tmp_path)
    res.mkdir(parents=True)
    (res / "cv_summary.json").write_text('{"pooled": {"runoff_r2": 0.9')
    (res / "cv_by_year.csv").write_text("test_year,other\n1990,1\n")
    (res / "model_metrics.json").write_text('{"speed": {}}')
    (res / "loss_by_spray_date.csv").write_text("sprayed,mean_pct_of_dose_lost\n03 Mar 1-15,0.07\n04 Apr")
    (res / "loss_after_spraying.csv").write_text("sprayed,days_after_spraying\n")
    (res / "france_by_year.csv").write_text("app_year,loss_gha_mean\n1979,1.2\n1980,")
    (res / "france_summary.json").write_text(json.dumps({"spraying": {"day": 1, "month": 3, "rate_kgha": 2.4},
                                                         "by_period": {"x": {}}, "worst_years_by_mean_loss": {}}))
    (res / "france_by_grid.csv").write_text("grid,LATITUDE\n1,45\n")
    (res / "autumn").mkdir()
    (res / "autumn" / "france_by_year.csv").write_text("app_year,loss_gha_mean\n1979,3.2\n1980,2.1\n")
    (res / "autumn" / "france_summary.json").write_text(
        json.dumps({"spraying": {"day": 15, "month": 10, "rate_kgha": 2.4}}))
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    scen = next(r for r in at.radio if r.label == "Scenario")
    assert scen.options == ["Spraying on 1 March", "Spraying on 15 October"]
    scen.set_value(scen.options[1]).run()
    assert not at.exception
    assert "the alarm table by share of the dose" not in texts(at)      # the summary itself is unreadable here


def test_app_without_models(tmp_path, monkeypatch):
    """No models at all: the advisor shows an error, the other tabs still work."""
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert any("could not be loaded" in e for e in errors(at))


# --------------------------------------------------------------------------- #
# Code review of 8 Dec 2026
# --------------------------------------------------------------------------- #
def test_simulated_years_are_named_with_the_year_of_their_weather():
    """The runs are labelled 1990-1999 but hold the weather of 2006-2015 (docs/DATA_REPORT.md)."""
    from runoffwatch.longrun import YEAR_SHIFT
    assert ad.YEAR_SHIFT == YEAR_SHIFT == 16
    assert ad.sim_year_text(1991) == "simulated year 1991 (weather of 2007)"
    assert ad.sim_year_text("1999", short=True) == "1999 (weather 2015)"
    assert ad.sim_year_text("all") == "all"
    assert ad.sim_years_text(range(1991, 2000)) == "the 9 simulated years 1991-1999 (weather of 2007-2015)"
    assert ad.sim_years_text([1994]) == "the simulated year 1994 (weather of 2010)"
    assert "2006-2015" in ad.YEAR_SHIFT_NOTE and "1990-1999" in ad.YEAR_SHIFT_NOTE


def test_tiny_losses_and_small_ratios_read_right():
    assert ad.fmt_loss(0.0004) == ad.fmt_loss(0.0, 0.0) == "practically none (less than 0.001 g/ha)"
    assert ad.fmt_loss(2.4, 0.1) == "2.40 g/ha (0.1% of the dose)"
    assert ad.fmt_loss(0.003, 0.0) == "0.003 g/ha (less than 0.001% of the dose)"
    assert ad.fmt_share(0) == "less than 0.001%" and ad.fmt_share(0.05) == "0.05%"
    ranked = pd.DataFrame({"spray_date": pd.to_datetime(["2026-03-03", "2026-03-04"]).date,
                           "predicted_loss_gha": [0.0, 0.0004]})
    text = ad.headline(ranked, 14)
    assert "0.00 g/ha" not in text and "**practically none (less than 0.001 g/ha)**" in text
    assert ad.ratio_text(3.2) == "about 3 times more" and ad.ratio_text(1.6) == "about 1.6 times more"
    assert ad.ratio_text(1.49) == ad.ratio_text(1.0) == ad.ratio_text(0.7) == "about the same"
    assert ad.ratio_text(0.5) == "about 2 times less" and ad.ratio_text(0.1) == "about 10 times less"
    assert ad.ratio_text(None) == "n/a"


@needs_models
def test_tabs_name_the_simulated_year_and_its_weather_year(monkeypatch):
    res = ROOT / ad.model_set(ROOT)["results"]
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    body = texts(at)
    if (res / "cv_summary.json").is_file():
        assert "Each of the 9 simulated years 1991-1999 (weather of 2007-2015) was hidden once." in body
        assert "years 1991-1999 was hidden once" not in body
    if list(res.glob("**/france_summary.json")):
        assert "Years here are real calendar years." in body and "simulated year 1991 (weather of 2007)" in body
    assert body.count(ad.YEAR_SHIFT_NOTE) >= 2
    autumn = {m.label: m.value for m in at.metric}.get("Autumn compared with spring")
    if autumn is not None:
        assert autumn.startswith("about") and ("times" in autumn or autumn == "about the same")


@needs_models
def test_risk_tab_says_when_its_table_leaves_out_days(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("delivered", "lstm.pt"))
    res = tmp_path / ad.model_set(tmp_path)["results"].relative_to(tmp_path)
    res.mkdir(parents=True)
    risk_table().replace({"since_spraying": {"after 16 weeks": "later"}}).to_csv(
        res / "risk_by_rain_and_time_share_of_dose.csv", index=False)
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert "the rain days after that are not counted" in texts(at)
    risk_table().to_csv(res / "risk_by_rain_and_time_share_of_dose.csv", index=False)
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception and "not counted" not in texts(at)


# --------------------------------------------------------------------------- #
# How often is the spray-day answer wrong? (a made-up spray_verdict_check.json)
# --------------------------------------------------------------------------- #
def fake_spray_check(kind="held_out_years") -> dict:
    def entry(n, pct, rule, events, said_ok, dangerous):
        copy = {"said_ok": said_ok, "dangerous": dangerous, "dangerous_share_of_ok": dangerous / said_ok,
                "ok_share": said_ok / events}
        return {"rule_5mm": rule, "horizon_days": n, "limit_pct": pct, "events": events,
                "methods": {"copy": copy,
                            "rain_total_fitted": {"said_ok": 500, "dangerous": 20, "dangerous_share_of_ok": 0.04,
                                                  "ok_share": 0.25},
                            "rain_day_20mm": {"said_ok": 1200, "dangerous": 15, "dangerous_share_of_ok": 0.0125,
                                              "ok_share": 0.6}},
                "rain_rules_nearly_as_good": ["rain_day_20mm"], "rain_rules_as_good_or_better": [],
                "rain_rule_nearly_as_good": True}
    return {"file_kind": kind, "headline": [entry(7, 0.1, "with", 2000, 1250, 12), entry(7, 0.1, "without", 2000, 1300, 14),
                                            entry(5, 0.2, "with", 2100, 1400, 7)]}


def test_spray_check_texts():
    check = fake_spray_check()
    text = ad.spray_check_caption(check, 7, 0.1)
    assert text == ("Checked against PRZM on 2,000 past sprayings in years the copy had never seen, with the weather that "
                    "really fell: when the copy said OK (7 days after spraying, 0.1% of the dose), PRZM had a high-loss "
                    "day after 12 (1.0%) of them. Errors of the weather forecast are not part of this check.")
    assert "(5 days after spraying, 0.2% of the dose)" in ad.spray_check_caption(check, 5, 0.2)
    assert "(7 days after spraying, 0.1% of the dose)" in ad.spray_check_caption(check, 3, 0.5)     # not there: 7 days, 0.1 %
    about = ad.spray_check_about(check)
    assert about.startswith(text)
    assert "more than a set amount of rain" in about and "was not as good as the copy" in about
    assert "20 mm of rain or more\" was nearly as good as the copy" in about and "the copy: 62%" in about
    # only the held-out-year file may say "years the copy had never seen"; no file, no text
    assert ad.spray_check_caption(fake_spray_check("new_runs")) is None
    assert ad.spray_check_caption(None) is None and ad.spray_check_about({}) is None
    broken = fake_spray_check()
    broken["headline"][0]["methods"]["copy"]["said_ok"] = 0
    assert ad.spray_check_caption(broken) is None


@needs_models
def test_app_shows_the_spray_check_only_when_it_exists(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "models", tmp_path / "models", ignore=shutil.ignore_patterns("delivered", "lstm.pt"))
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert "Checked against PRZM" not in texts(at)
    path = tmp_path / ad.SPRAY_CHECK_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(fake_spray_check()))
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert not errors(at), errors(at)
    captions = [str(c.value) for c in at.caption]
    assert any(c.startswith("Checked against PRZM on 2,000 past sprayings") for c in captions)
    assert "- How often the answer of \"Should I spray?\" is wrong: Checked against PRZM" in texts(at)
