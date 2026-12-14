"""Tests for runoffwatch.inputcheck: warnings about .inp settings, with their FOCUS source (information only)."""

from __future__ import annotations

import pandas as pd
import pytest
from conftest import DEFAULT_HORIZONS, full_inp_lines, write_full_inp

from runoffwatch import inputcheck as ic
from runoffwatch.__main__ import main

SOIL = next(i for i, l in enumerate(full_inp_lines()) if l.startswith("Soil Series"))


def lines_with(*, henry="0.37E-06", dair="4300", enpy="22.70", moist=("2", "0.70", "1"), cn=(81, 81, 86, 91),
               kd=None):
    """A full synthetic .inp (conftest layout) with the checked settings replaced."""
    horizons = None
    if kd is not None:
        horizons = [dict(DEFAULT_HORIZONS[0], kd=kd), *DEFAULT_HORIZONS[1:]]
    lines = full_inp_lines(cn=cn, horizons=horizons)
    lines[SOIL + 2] = f"{dair:>8}{henry:>8}{enpy:>8}"
    lines[SOIL + 7] = "".join(f"{v:>8}" for v in moist)
    return lines


def warnings_for(tmp_path, **kw):
    r = ic.check_inp(write_full_inp(tmp_path / "x.inp", lines_with(**kw)))
    assert r["readable"], r["note"]
    return r["warnings"]


def test_line_numbers_match_the_logbook_layout(tmp_path):
    """Ten-year run: Henry line 41, moisture line 46, curve numbers line 12 (as in the course instructions)."""
    s = ic.read_input_settings(write_full_inp(tmp_path / "x.inp", lines_with()))
    assert (s["line_vol"], s["line_moist"], s["line_cn"]) == (41, 46, 12)
    assert (s["dair"], s["henry"], s["enthalpy"]) == (4300.0, 0.37e-6, 22.7)
    assert (s["absrel"], s["walker"], s["refmoist"]) == (2, 0.7, 1.0)
    assert s["cn"] == [81, 81, 86, 91]
    assert s["h1_kd"] == pytest.approx(DEFAULT_HORIZONS[0]["kd"])


@pytest.mark.parametrize("refmoist", ["1", "100"])
def test_focus_settings_and_both_reference_moistures_pass(tmp_path, refmoist):
    assert warnings_for(tmp_path, moist=("2", "0.70", refmoist)) == []


def test_high_henry(tmp_path):
    w = warnings_for(tmp_path, henry="0.30E-01")
    assert len(w) == 1
    assert "above 0.0001" in w[0] and "Logbook PRZM runs" in w[0] and "Record 26" in w[0]
    assert "weakly sorbing" not in w[0]                         # topsoil Kd 2.265
    assert warnings_for(tmp_path, henry="0.10E-03") == []       # exactly the limit is fine


def test_high_henry_with_weak_sorption_is_worded_more_strongly(tmp_path):
    w = warnings_for(tmp_path, henry="0.10E-02", kd=0.5)
    assert len(w) == 1 and "weakly sorbing" in w[0] and "mass error is likely" in w[0]
    assert warnings_for(tmp_path, henry="0.10E-05", kd=0.5) == []   # weak sorption alone is no warning


def test_curve_numbers_outside_50_to_100(tmp_path):
    w = warnings_for(tmp_path, cn=(45, 81, 86, 91))
    assert len(w) == 1 and "Curve number 45 for crop period 1" in w[0] and "5.6.3" in w[0]


def test_reference_moisture_and_flag(tmp_path):
    w = warnings_for(tmp_path, moist=("2", "0.70", "50"))
    assert len(w) == 1 and "REFMOIST is 50" in w[0] and "Record 32b" in w[0] and "Landau" in w[0]
    w = warnings_for(tmp_path, moist=("1", "0.70", "100"))
    assert len(w) == 1 and "ABSREL is 1" in w[0]


def test_fixed_focus_values(tmp_path):
    w = warnings_for(tmp_path, dair="5000", enpy="20.00", moist=("2", "0.50", "1"))
    assert len(w) == 3
    assert "Air diffusion coefficient 5000" in w[0] and "4300" in w[0]
    assert "Enthalpy of vaporisation 20" in w[1] and "22.7" in w[1]
    assert "Walker exponent 0.5" in w[2] and "0.7" in w[2]


def test_unreadable_file_is_a_note_not_an_error(tmp_path):
    p = tmp_path / "short.inp"
    p.write_text("Run 1\nChemical Input Data:\n")
    r = ic.check_inp(p)
    assert not r["readable"] and r["warnings"] == [] and r["note"].startswith("not checked")


def test_folder_and_command(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write_full_inp(tmp_path / "a" / "ok.inp", lines_with())
    write_full_inp(tmp_path / "b" / "RUN.INP", lines_with(henry="0.30E-01"))
    t = ic.check_inputs(tmp_path)
    assert list(t["n_warnings"]) == [0, 1]
    out = tmp_path / "res" / "inputs.csv"
    assert main(["inputcheck", str(tmp_path), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "RUN.INP" in printed and "with warnings: 1" in printed
    assert len(pd.read_csv(out)) == 2
    with pytest.raises(SystemExit, match="not found"):
        main(["inputcheck", str(tmp_path / "missing")])
