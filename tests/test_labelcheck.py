"""Tests for runoffwatch.labelcheck: our Task-1 checker on runs labelled by another group.

The run folders are small and made up, in the other group's layout (laeufe_uebersicht.csv,
ergebnisse/<Nr>_<substance>/<variant>/eingabe.inp, ausgabe.out, ausgabe.zts; no .met, no mc.log).
PRZM writes 1916 for 2016 in these files, so the fake files do the same.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from runoffwatch import labelcheck, quality
from runoffwatch.__main__ import main

TOL = quality.BALANCE_TOLERANCE
DAYS = 731                                    # 1 Jan 2016 - 31 Dec 2017
HEADER = ("Nr;Wirkstoff;Variante;Henry_dimlos;Jahre;simuliert;Bilanz;Bilanz_relativ_zu_Henry0;"
          "Bilanz_Klasse;Grund")

# (nr, substance, variant) -> (balance errors per year, days in the .ZTS, label row after the variant)
RUNS = {
    (1, "Alpha", "henry_0"): ([1e-8, 2e-8], DAYS, "0;2;vollständig;0.77;1;plausibel;"),
    (1, "Alpha", "henry_berechnet"): ([1e-8, 0.5], DAYS, "1e-05;2;vollständig;0.77;1.0;plausibel;"),
    (1, "Alpha", "henry_ppdb"): ([TOL, 1e-9], DAYS, "1e-05;2;vollständig;0.77;1.0;plausibel;"),
    (2, "Beta", "henry_0"): ([1e-8, 3e-4], DAYS, "0;2;vollständig;0.9;1.2;leicht erhöht;"),
    (2, "Beta", "henry_kuenstlich_1e-01"): ([1e-8], 300, "0.1;1;abgebrochen nach 1 Jahren;9;9;Massenfehler;Scan"),
    (2, "Beta", "henry_kuenstlich_1e-02"): ([1e-8, "NaN"], DAYS, "0.01;2;vollständig;5e3;6e3;Massenfehler;Scan"),
}
NOT_SIMULATED = "3;Gamma;nicht gerechnet;;;nicht gerechnet;;;nicht gerechnet;1/n fehlt"


def write_inp(path):
    lines = ["Run 1", "     2", "  121115  100616  310716       1", "  121116  100617  310717       1",
             "Chemical Input Data: ",
             *[f"    {n:<7} TSER   0   0  {f}" for n, f in
               (("RUNF", "10.0"), ("ESLS", "1.E3"), ("PRCP", "10.0"), ("INFL", "10.0"),
                ("RFLX1", "1.E8"), ("EFLX1", "1.E8"), ("TPAP", "1.0"))]]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def write_zts(path, days):
    from conftest import zts_header, zts_line

    dates = pd.date_range("1916-01-01", periods=days, freq="D")      # as PRZM prints 2016
    rows = []
    for i, d in enumerate(dates):
        rain = 12.0 if i % 9 == 4 else 0.0
        runoff = 1.5 if rain else 0.0
        applied = 1e-5 if (d.month, d.day) == (3, 1) else 0.0       # 1.0 kg/ha on 1 March
        rows.append(zts_line(d, [runoff, 0.0, rain, rain * 0.8, 0.02 if runoff else 0.0, 0.0, applied]))
    path.write_text("\n".join(zts_header() + rows) + "\n")


@pytest.fixture(scope="module")
def labelled(tmp_path_factory):
    from conftest import STABLE_DECAY, write_out

    root = tmp_path_factory.mktemp("labelled") / "Data for test"
    rows = [HEADER]
    for (nr, name, variant), (balance, days, label) in RUNS.items():
        run = root / "ergebnisse" / f"{nr:03d}_{name}" / variant
        run.mkdir(parents=True)
        write_inp(run / "eingabe.inp")
        write_zts(run / "ausgabe.zts", days)
        write_out(run / "ausgabe.out", STABLE_DECAY[:len(balance)], balance)
        rows.append(f"{nr};{name};{variant};{label}")
    rows.append(NOT_SIMULATED)
    (root / labelcheck.LABEL_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    return root


@pytest.fixture(scope="module")
def checked(labelled):
    return labelcheck.check_labelled_runs(labelled)


def row(t, run_id):
    return t.set_index("run_id").loc[run_id]


@pytest.mark.parametrize("simulated, cls, expected", [
    ("vollständig", "plausibel", "plausible"),
    ("vollständig", "leicht erhöht", "slightly elevated"),
    ("vollständig", "Massenfehler", "mass error"),
    ("abgebrochen nach 3 Jahren", "Massenfehler", "aborted"),
    ("kein Output", "", "aborted"),
    ("nicht gerechnet", "nicht gerechnet", None),
])
def test_their_class(simulated, cls, expected):
    assert labelcheck.their_class(simulated, cls) == expected


def test_read_labels_drops_runs_that_were_not_simulated(labelled):
    lab = labelcheck.read_labels(labelled / labelcheck.LABEL_FILE)
    assert len(lab) == len(RUNS)
    assert "Gamma" not in set(lab["substance"])
    assert list(lab.columns[:3]) == ["nr", "substance", "variant"]       # the byte-order mark is gone


def test_runs_have_no_met_file(labelled):
    assert not list(labelled.rglob("*.met")) and not list(labelled.rglob("mc.log"))


def test_run_ids_are_unique_although_variant_folders_repeat(checked):
    t, _ = checked
    assert t["run_id"].is_unique
    assert {"001_Alpha/henry_0", "002_Beta/henry_0"} <= set(t["run_id"])


def test_years_are_read_as_2016_and_warm_up_matches_the_crop_lines(checked):
    t, s = checked
    r = row(t, "001_Alpha/henry_0")
    assert pd.Timestamp(r["start"]) == pd.Timestamp("2016-01-01")
    assert pd.Timestamp(r["clean_from"]) == pd.Timestamp("2016-11-12")
    assert s["information_only"]["warm_up_until"] == "2016-11-12"


@pytest.mark.parametrize("run_id, verdict, words", [
    ("001_Alpha/henry_0", "trusted", "full length"),
    ("001_Alpha/henry_berechnet", "not trusted", "balance error up to 0.5"),
    ("001_Alpha/henry_ppdb", "trusted", "<= 0.001"),                   # exactly at the tolerance
    ("002_Beta/henry_0", "trusted", "full length"),
    ("002_Beta/henry_kuenstlich_1e-01", "not trusted", "crashed"),
    ("002_Beta/henry_kuenstlich_1e-02", "not trusted", "not a number"),
])
def test_verdict_and_reason(checked, run_id, verdict, words):
    r = row(checked[0], run_id)
    assert r["our_verdict"] == verdict
    assert words in r["reason"]


def test_verdict_is_the_balance_rule_of_quality(checked):
    t, _ = checked
    full = t["n_days"].max()
    rule = (t["max_balance_error"] <= quality.BALANCE_TOLERANCE) & (t["n_days"] == full)
    assert ((t["our_verdict"] == "trusted") == rule).all()


def test_confusion_table_and_disagreements(checked):
    _, s = checked
    assert s["runs_compared"] == len(RUNS)
    assert s["confusion_table"] == {
        "trusted": {"plausible": 2, "slightly elevated": 1, "mass error": 0, "aborted": 0},
        "not trusted": {"plausible": 1, "slightly elevated": 0, "mass error": 1, "aborted": 1},
    }
    assert s["agreement"] == 4
    assert {d["run_id"] for d in s["disagreements"]} == {"001_Alpha/henry_berechnet", "002_Beta/henry_0"}
    assert all(d["reason"] for d in s["disagreements"])
    assert s["label_rows_without_run_folder"] == [] and s["run_folders_without_label"] == []


def test_skipped_sub_checks_are_named(checked):
    skipped = checked[1]["sub_checks_skipped"]
    assert any(".met" in k for k in skipped)
    assert any("mc.log" in k for k in skipped)


def test_label_without_folder_is_reported(labelled, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(labelled, copy)
    shutil.rmtree(copy / "ergebnisse" / "002_Beta" / "henry_0")
    _, s = labelcheck.check_labelled_runs(copy)
    assert s["runs_compared"] == len(RUNS) - 1
    assert s["label_rows_without_run_folder"] == ["2 Beta / henry_0"]


def test_command_writes_json_and_small_csv(labelled, tmp_path, capsys):
    res = tmp_path / "results"
    assert main(["labelcheck", str(labelled), "--results", str(res)]) == 0
    s = json.loads((res / labelcheck.OUT_JSON).read_text())
    assert s["agreement"] == 4 and s["data_folder"] == "Data for test"
    csv = pd.read_csv(res / labelcheck.OUT_CSV)
    assert len(csv) == len(RUNS)
    assert {"run_id", "substance", "variant", "their_class", "our_verdict", "reason"} <= set(csv.columns)
    assert not {"rain_mm", "runoff_mm", "pest_runoff_gha", "date"} & set(csv.columns)   # no time series
    assert "disagree: 2" in capsys.readouterr().out


def test_command_without_label_file(tmp_path):
    with pytest.raises(SystemExit, match="laeufe_uebersicht.csv"):
        main(["labelcheck", str(tmp_path), "--results", str(tmp_path / "r")])


def test_input_range_check_is_information_only(checked, labelled, tmp_path):
    """The input check adds a column and a count; the short test .inp files cannot be read, so all say why."""
    t, s = checked
    assert t["input_warnings"].str.startswith("not checked").all()
    assert sum(s["information_only"]["runs_with_input_warnings"].values()) == 0
    # a full .inp with the template Henry value 0.03 is flagged, and the verdict does not change
    from conftest import write_full_inp

    copy = tmp_path / "copy"
    import shutil
    shutil.copytree(labelled, copy)
    run = copy / "ergebnisse" / "001_Alpha" / "henry_0"
    write_full_inp(run / "eingabe.inp", henry_field="0.30E-01")
    t2, s2 = labelcheck.check_labelled_runs(copy)
    r = row(t2, "001_Alpha/henry_0")
    assert "Henry constant 0.03" in r["input_warnings"]
    assert r["our_verdict"] == row(t, "001_Alpha/henry_0")["our_verdict"]
    assert s2["information_only"]["runs_with_input_warnings"]["plausible"] == 1
