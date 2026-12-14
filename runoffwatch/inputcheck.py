"""
Input-range check of PRZM `.inp` files: settings that are known to break a run or that differ from FOCUS.

This is information for the Task-1 checker. It never changes a verdict: a run with a warning here can
still be trusted, and a run without one can still be broken. It only says which input settings are worth
a second look before the results are used, and where the reference value comes from.

Where the numbers are in the file (the layout xLandscape writes, the same as `przm_inp` and `rerun` read;
line numbers for a ten-year run, found from the "Soil Series" marker line so that other run lengths work):

    line 12         4 curve numbers, one per crop period            (FOCUS_SWS_APPENDIX_K, Record 9E)
    line 41         DAIR HENRYK ENPY in 8-character columns         (Record 26)
    line 46         ABSREL B-VALUE REFMOIST                         (Record 32b)
    horizon 1       Kd is the 5th number of its third line          (Record 37)

What is checked (each warning names its source):
  - Henry constant above 1e-4 (dimensionless, P·M/(C·R·T)): the course's PRZM test runs ("Logbook PRZM
    runs", section 7) keep the mass balance constant only up to about 1e-4; at 1e-2 the sinks are 1.19
    times the applied amount, at 3e-2 3.53 times. Weakly sorbing substances (topsoil Kd below 1) were
    already 20 to 45 % too high at 1e-3, so the wording is stronger when Kd is known and below 1.
  - Curve numbers outside 50 to 100. PRZM computes the runoff volume from the curve number (FOCUS SWS final
    report, section 5.6.3); FOCUS R1 winter cereals use 81, 81, 86, 91 (FOCUS_SWS_APPENDIX_D, Table D.4).
  - ABSREL other than 2, or REFMOIST other than 1 or 100. FOCUS_SWS_APPENDIX_K, Record 32b: with ABSREL = 2
    the reference moisture is "percent of field capacity" (so 100); this project uses 1, because with 100
    the decay was about 25 times too slow in the program build used here (docs/PROJECT_HANDOFF.md, 5.1).
    Which one is right is still open for the model owner in Landau, so both values pass.
  - Air diffusion coefficient other than 4300 cm²/day, enthalpy of vaporisation other than 22.7 kcal/mol,
    Walker exponent other than 0.7: fixed FOCUS values (FOCUS_SWS_APPENDIX_K, Records 26 and 32b; FOCUS
    SWS final report, sections 7.3 and 7.4).
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

HENRY_LIMIT = 1e-4          # mass balance constant up to here in the course's test runs
WEAK_SORPTION_KD = 1.0      # topsoil Kd below this: balance off already at Henry 1e-3
CN_RANGE = (50.0, 100.0)
ABSREL_FOCUS = 2
REFMOIST_ACCEPTED = (1.0, 100.0)   # 100 = the manual's wording, 1 = what this project uses (open question)
FOCUS_DAIR = 4300.0         # cm²/day
FOCUS_ENPY = 22.7           # kcal/mol
FOCUS_WALKER = 0.7

SRC_LOGBOOK = "Logbook PRZM runs (course instructions), section 7"
SRC_HENRY = "FOCUS_SWS_APPENDIX_K, Record 26"
SRC_CN = ("FOCUS SWS final report, section 5.6.3 (runoff volume from the curve number); "
          "FOCUS_SWS_APPENDIX_D, Table D.4 (R1 winter cereals: 81, 81, 86, 91)")
SRC_MOIST = "FOCUS_SWS_APPENDIX_K, Record 32b"
SRC_DAIR = "FOCUS_SWS_APPENDIX_K, Record 26; FOCUS SWS final report, section 7.3"
SRC_WALKER = "FOCUS_SWS_APPENDIX_K, Record 32b; FOCUS SWS final report, section 7.4"


class InputCheckError(ValueError):
    """The .inp file does not have the layout this check expects."""


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def read_input_settings(path: str | Path) -> dict:
    """The settings this check needs, with their 1-based line numbers.

    Returns dair, henry, enthalpy (line_vol), absrel, walker, refmoist (line_moist), cn (list of 4 or None,
    line_cn) and h1_kd (None if the horizon block is not where expected). Raises InputCheckError when the
    marker line or the two chemical lines cannot be read.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    soil = next((i for i, l in enumerate(lines) if l.startswith("Soil Series")), None)
    if soil is None:
        raise InputCheckError("no 'Soil Series' line (not a full PRZM .inp file)")
    try:
        vol = lines[soil + 2]
        out = {"dair": float(vol[0:8]), "henry": float(vol[8:16]), "enthalpy": float(vol[16:24]),
               "line_vol": soil + 3}
        m = lines[soil + 7].split()
        out.update(absrel=int(float(m[0])), walker=float(m[1]), refmoist=float(m[2]), line_moist=soil + 8)
    except (IndexError, ValueError) as e:
        raise InputCheckError(f"chemical lines after 'Soil Series' not readable ({e})") from None
    out["line_cn"] = 12
    try:
        cn = [float(x) for x in lines[11].split()]
        out["cn"] = cn if len(cn) == 4 else None
    except (IndexError, ValueError):
        out["cn"] = None
    try:
        first = lines[soil + 9].split()
        third = lines[soil + 11].split()
        out["h1_kd"] = float(third[4]) if int(float(first[0])) == 1 else None
    except (IndexError, ValueError):
        out["h1_kd"] = None
    return out


def check_settings(s: dict) -> list[str]:
    """Plain-English warnings for the settings of one .inp file (see the module text). Empty: nothing found."""
    w = []
    h, kd = s["henry"], s.get("h1_kd")
    if h > HENRY_LIMIT:
        text = (f"Henry constant {h:.3g} (line {s['line_vol']}, second value, dimensionless = P·M/(C·R·T), "
                f"{SRC_HENRY}) is above {HENRY_LIMIT:g}. In the course's PRZM test runs the mass balance stays "
                f"constant only up to about {HENRY_LIMIT:g} and is wrong above it (1.19 times the applied amount "
                f"at 1e-2, 3.53 at 3e-2; {SRC_LOGBOOK}).")
        if kd is not None and kd < WEAK_SORPTION_KD:
            text += (f" The topsoil Kd is {kd:g}, below {WEAK_SORPTION_KD:g}: weakly sorbing substances were "
                     "already 20 to 45 % too high at 1e-3, so a mass error is likely. Check the mass balance of "
                     "this run.")
        else:
            text += " Check the value and the mass balance of this run."
        w.append(text)
    cn = s.get("cn")
    if cn is None:
        w.append(f"Curve numbers on line {s['line_cn']} not readable as 4 numbers; not checked.")
    else:
        bad = [(i + 1, c) for i, c in enumerate(cn) if not CN_RANGE[0] <= c <= CN_RANGE[1]]
        for period, c in bad:
            w.append(f"Curve number {c:g} for crop period {period} (line {s['line_cn']}) is outside "
                     f"{CN_RANGE[0]:g} to {CN_RANGE[1]:g}. PRZM computes the runoff volume from it, so the "
                     f"runoff of this run is unusual or the value is a typing error ({SRC_CN}).")
    if s["absrel"] != ABSREL_FOCUS:
        w.append(f"Reference-moisture flag ABSREL is {s['absrel']} (line {s['line_moist']}, first value); FOCUS "
                 f"runs and the course runs use {ABSREL_FOCUS} = reference moisture relative to field capacity "
                 f"({SRC_MOIST}). With 1 the reference is read as volume % instead.")
    if not any(_same(s["refmoist"], r) for r in REFMOIST_ACCEPTED):
        w.append(f"Reference moisture REFMOIST is {s['refmoist']:g} (line {s['line_moist']}, third value), "
                 "neither 100 (percent of field capacity, the wording of the manual) nor 1 (field capacity as "
                 "a fraction, what this project uses because 100 made decay about 25 times too slow in this "
                 f"program build; still open for the model owner in Landau) ({SRC_MOIST}).")
    if not _same(s["dair"], FOCUS_DAIR):
        w.append(f"Air diffusion coefficient {s['dair']:g} cm²/day (line {s['line_vol']}, first value) differs "
                 f"from the fixed FOCUS value {FOCUS_DAIR:g} ({SRC_DAIR}).")
    if not _same(s["enthalpy"], FOCUS_ENPY):
        w.append(f"Enthalpy of vaporisation {s['enthalpy']:g} kcal/mol (line {s['line_vol']}, third value) "
                 f"differs from the fixed FOCUS value {FOCUS_ENPY:g} ({SRC_DAIR}).")
    if not _same(s["walker"], FOCUS_WALKER):
        w.append(f"Walker exponent {s['walker']:g} (line {s['line_moist']}, second value) differs from the "
                 f"FOCUS default {FOCUS_WALKER:g}, which FOCUS says not to change without a scientific "
                 f"reason ({SRC_WALKER}).")
    return w


def check_inp(path: str | Path) -> dict:
    """{"path", "readable", "warnings": [...], "note"}: the check of one .inp file; never raises for a bad file."""
    try:
        s = read_input_settings(path)
    except (OSError, InputCheckError) as e:
        return {"path": str(path), "readable": False, "warnings": [], "note": f"not checked: {e}"}
    return {"path": str(path), "readable": True, "warnings": check_settings(s), "note": "",
            "henry": s["henry"], "h1_kd": s["h1_kd"], "absrel": s["absrel"], "refmoist": s["refmoist"]}


def find_inp_files(target: str | Path) -> list[Path]:
    """The .inp file itself, or every .inp file below a folder (any letter case), sorted."""
    target = Path(target)
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(target)
    return sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() == ".inp")


def check_inputs(target: str | Path) -> pd.DataFrame:
    """One row per .inp file: path, readable, n_warnings, warnings (joined with ' | '), note, key settings."""
    rows = []
    for p in find_inp_files(target):
        r = check_inp(p)
        rows.append({**{k: v for k, v in r.items() if k != "warnings"}, "n_warnings": len(r["warnings"]),
                     "warnings": " | ".join(r["warnings"])})
    cols = ["path", "readable", "n_warnings", "warnings", "note", "henry", "h1_kd", "absrel", "refmoist"]
    return pd.DataFrame(rows, columns=cols)
