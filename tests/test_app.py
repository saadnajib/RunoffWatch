"""Tests for the Streamlit app (`app.py`, run in-process with AppTest) and its helpers (runoffwatch.appdata)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from runoffwatch import appdata as ad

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
    assert text.startswith("Lowest predicted loss: spraying on **Tue 3 Mar 2026**: **0.50 g/ha** in the following 14 days.")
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
                    days = 150 if (time, rain) == ("later", "50+") else 1000          # one cell with too few rain days
                    chance = max(0, min(100, 25 * j - 15 * i + shift + extra))
                    rows.append({"limit_pct": limit, "sprayed": sprayed, "since_spraying": time, "rain_today_mm": rain,
                                 "rain_days": days, "high_loss_days": days * chance // 100})
    return pd.DataFrame(rows)


def test_risk_grid_and_rule_of_thumb():
    t = risk_table()
    assert ad.sprayed_options(t) == {"All sprayings": "all", "Spring (Feb-Apr)": "spring (Feb-Apr)"}
    assert list(ad.sprayed_options(t.assign(sprayed=["autumn (Oct-Nov)", "all", "spring (Feb-Apr)"] * (len(t) // 3)))) == [
        "All sprayings", "Spring (Feb-Apr)", "Autumn (Oct-Nov)"]
    g = ad.risk_grid(t, 0.1, "all")
    assert len(g) == 36 and list(dict.fromkeys(g["time"]))[0] == "Week 1" and list(dict.fromkeys(g["rain"]))[-1] == "50+ mm"
    assert ad.risk_chance(g, "week 1", "20-30") == 75 and ad.risk_chance(g, "week 2", "20-30") == 60
    assert g.loc[(g.since_spraying == "week 1") & (g.rain_today_mm == "20-30"), "label"].item() == "75%"
    few = g[(g.since_spraying == "later") & (g.rain_today_mm == "50+")].iloc[0]
    assert few["label"] == "too few" and few["chance"] != few["chance"]              # fewer than 200 rain days: not shown
    assert ad.risk_chance(g, "later", "50+") is None and ad.risk_chance(g, "week 9", "50+") is None
    # week 1: 0, 25, 50, 75 ...; week 2: 0, 10, 35, 60 ... -> both reach 50 % from the class 20-30 mm
    assert ad.rule_of_thumb(g) == 20
    assert ad.rule_of_thumb(ad.risk_grid(t, 0.5, "spring (Feb-Apr)")) == 50          # stricter limit: only the heaviest rain
    assert ad.rule_of_thumb(g, level=101) is None
    assert ad.risk_grid(t, 0.2, "all").empty and ad.risk_grid(t, 0.1, "autumn (Oct-Nov)").empty


# --------------------------------------------------------------------------- #
# The app itself (in-process, no browser)
# --------------------------------------------------------------------------- #
def run_app(cwd: Path, monkeypatch):
    """Run app.py in-process with `cwd` as the working directory (skipped without streamlit)."""
    pytest.importorskip("streamlit")
    pytest.importorskip("lightgbm")
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(cwd)
    at = AppTest.from_file(APP, default_timeout=120)
    return at.run()


def texts(at) -> str:
    parts = ([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
             + [x.value for x in at.success])
    return "\n".join(str(p) for p in parts)


def errors(at) -> list[str]:
    return [str(e.value) for e in at.error]


needs_models = pytest.mark.skipif(not (ROOT / "models/meta.json").exists(), reason="no trained models in the repo")


@needs_models
def test_app_with_repo_files(monkeypatch):
    at = run_app(ROOT, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["Pick a spray day", "Risk calendar", "Is the copy right?", "Spring or autumn?",
                                         "45 years of weather", "About"]
    body = texts(at)
    assert "Project task: 4, the spray-day advisor." in body        # every tab names its project task
    assert "1 g/ha or more" not in body                             # the limit is a share of the dose now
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
    at.slider[0].set_value(8.0).run()
    assert not at.exception
    if not errors(at):
        slider = {s.label: s for s in at.slider}
        slider["Number of candidate days"].set_value(14).run()
        at.date_input[0].set_value(pd.Timestamp("2026-03-20").date()).run()   # late in the example weather
        assert not at.exception
        assert any("not ranked" in str(w.value) for w in at.warning)     # windows past the end of the weather
        day = next(s for s in at.selectbox if s.label == "Spray day to look at")
        day.set_value(day.options[-1]).run()
        assert not at.exception
    at.radio[0].set_value("Upload my own CSV").run()
    assert not at.exception
    assert "Upload a file to continue" in texts(at)


def dose_box(at):
    return next(n for n in at.number_input if n.label == "Dose (kg/ha)")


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
