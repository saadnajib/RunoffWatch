"""
Task 1 on runs that someone else labelled: does our checker agree with their verdict?

The labelled runs come in a different layout from ours:

    <folder>/laeufe_uebersicht.csv                 one row per run, ';'-separated, German headers
    <folder>/ergebnisse/<Nr>_<substance>/<variant>/eingabe.inp, ausgabe.out, ausgabe.zts

There is no weather file (.met) and no run log (mc.log). This module is a thin adapter: it finds
the files under their names and calls the functions of `quality` and `przm_io` unchanged, one run at
a time (the `quality` tables are keyed by folder name, and here every substance has a folder called
`henry_0`, so the run id is `<Nr>_<substance>/<variant>`).

Our verdict is the rule `audit --trust balance` uses for the corrected data (quality.build_run_quality):
a run is trusted when PRZM's own yearly pesticide balance error stays at or below
quality.BALANCE_TOLERANCE and the run is as long as the longest run in the folder (not crashed).
The decay rule (przm_io.check_soil_decay) and "runoff more than applied" are reported as well, for
information only, as `qc` does. So is the input-range check of the .inp file (`inputcheck`: Henry constant,
curve numbers, reference moisture, fixed FOCUS values), in the column `input_warnings`. Nothing here
changes the rule; the labels are only compared with it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import quality
from .inputcheck import check_inp
from .przm_io import _one, check_soil_decay, read_zts
from .przm_spikes import daily_features

LABEL_FILE = "laeufe_uebersicht.csv"
RESULTS_DIR = "ergebnisse"
OUT_JSON = "labelled_runs_check.json"
OUT_CSV = "labelled_runs_check.csv"

# their completion label and balance class -> English
NOT_SIMULATED = "nicht gerechnet"
CLASSES = {"plausibel": "plausible", "leicht erhöht": "slightly elevated", "Massenfehler": "mass error"}
THEIR_ORDER = ["plausible", "slightly elevated", "mass error", "aborted"]
OUR_ORDER = ["trusted", "not trusted"]

# sub-checks of our Task-1 checker that cannot be run on these folders, and why
SKIPPED_CHECKS = {
    "weather check (rain in .met = PRCP in .ZTS)": "no .met weather file in these runs",
    "run log scan (ERROR lines in mc.log)": "no mc.log in these runs",
    "envelope rule (loss per mm of runoff above the reference year)": (
        "made for one substance on many fields, learned from a clean first year; here 84 substances "
        "on one field, and the artificial Henry runs break in the first year already, so there is no "
        "clean reference. For the corrected data it is information only anyway"),
}


# --------------------------------------------------------------------------- #
# Their labels
# --------------------------------------------------------------------------- #
def their_class(simulated: str, balance_class: str) -> str | None:
    """'aborted' for runs that did not finish, else the balance class in English; None = not simulated."""
    simulated, balance_class = str(simulated).strip(), str(balance_class).strip()
    if simulated == NOT_SIMULATED:
        return None
    if simulated.startswith("abgebrochen") or simulated == "kein Output":
        return "aborted"
    return CLASSES.get(balance_class, f"unknown: {balance_class}")


def read_labels(csv_path: str | Path) -> pd.DataFrame:
    """One row per simulated run: nr, substance, variant, their_class, their balance numbers.

    Rows of substances that were not simulated are dropped (there is no run to check)."""
    d = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    d = d.rename(columns=lambda c: c.strip())
    out = pd.DataFrame({
        "nr": pd.to_numeric(d["Nr"], errors="coerce"),
        "substance": d["Wirkstoff"].str.strip(),
        "variant": d["Variante"].str.strip(),
        "their_completion": d["simuliert"].str.strip(),
        "their_balance_class": d["Bilanz_Klasse"].str.strip(),
        "their_balance_ratio": (pd.to_numeric(d["Bilanz_relativ_zu_Henry0"], errors="coerce")
                                if "Bilanz_relativ_zu_Henry0" in d else np.nan),
    })
    out["their_class"] = [their_class(s, b) for s, b in zip(out["their_completion"], out["their_balance_class"])]
    return out[out["their_class"].notna()].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Adapter: their folder layout and file names -> our checks
# --------------------------------------------------------------------------- #
def results_root(folder: str | Path) -> Path:
    folder = Path(folder)
    return folder / RESULTS_DIR if (folder / RESULTS_DIR).is_dir() else folder


def run_folders(folder: str | Path) -> pd.DataFrame:
    """Every <substance>/<variant> folder: run_id, nr, variant, path, status (quality.folder_status)."""
    root = results_root(folder)
    st = quality.folder_status(root)
    if st.empty:
        return pd.DataFrame(columns=["run_id", "nr", "variant", "path", "status"])
    nr = st["batch"].map(lambda b: int(m.group(1)) if (m := re.match(r"(\d+)_", b)) else np.nan)
    return pd.DataFrame({"run_id": st["batch"] + "/" + st["run"], "nr": nr, "variant": st["run"],
                         "path": [root / b / r for b, r in zip(st["batch"], st["run"])], "status": st["status"]})


def to_four_digit_years(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """PRZM writes 1916 for 2016 in these runs. Same rule as przm_io for two-digit years:
    a year before 1950 is moved up by 100 years (so .ZTS dates match the .inp crop dates)."""
    years = np.where(index.year < 1950, index.year + 100, index.year)
    return pd.to_datetime(dict(year=years, month=index.month, day=index.day))


def read_run_without_met(run: Path) -> pd.DataFrame:
    """The .ZTS of one run in plain units (przm_io.read_zts), without the .met weather check."""
    inp = _one(run, r".*\.inp")
    zts = read_zts(_one(run, r".*\.zts"), inp)
    zts.index = pd.DatetimeIndex(to_four_digit_years(zts.index), name="date")
    return daily_features(zts)


def input_warnings(run: Path) -> str:
    """The input-range warnings of the run's .inp file, joined with ' | ' ('' = none; information only)."""
    inp = sorted(p for p in Path(run).iterdir() if p.suffix.lower() == ".inp")
    if len(inp) != 1:
        return f"not checked: {len(inp)} .inp files"
    r = check_inp(inp[0])
    return " | ".join(r["warnings"]) if r["readable"] else r["note"]


def check_run(run: Path) -> dict:
    """All sub-checks of one run that work without a .met file (quality functions, one run at a time)."""
    row = {"readable": False, "n_days": np.nan, "start": pd.NaT, "end": pd.NaT,
           "max_balance_error": np.nan, "has_out": False, "decay_rule_unstable": None,
           "runoff_exceeds_applied": None, "clean_from": pd.NaT, "read_error": "",
           "input_warnings": input_warnings(run)}
    try:
        df = read_run_without_met(run)
    except Exception as e:  # one bad run must not stop the others
        row["read_error"] = f"{type(e).__name__}: {e}"[:200]
        return row
    row.update(readable=True, n_days=len(df), start=df.index.min(), end=df.index.max())
    out = [p for p in run.iterdir() if p.suffix.lower() == ".out"]
    if out:
        row["has_out"] = True
        bal = quality.balance_error_table([run])
        row["max_balance_error"] = float(bal.iloc[0]) if len(bal) else np.nan
        row["decay_rule_unstable"] = bool(check_soil_decay(out[0]))
    if {"applied_gha", "pest_runoff_gha"} <= set(df):           # same test as przm_io.read_run
        cum = df[["applied_gha", "pest_runoff_gha"]].groupby(df.index.year).sum().cumsum()
        row["runoff_exceeds_applied"] = bool((cum["pest_runoff_gha"] > cum["applied_gha"]).any())
    row["clean_from"] = quality.warm_up_table([run], pd.Series({run.name: row["start"]})).iloc[0]
    return row


def verdict(row: pd.Series, full_days: float) -> tuple[str, str]:
    """Our verdict and its reason (the trust rule of quality.build_run_quality with trust='balance')."""
    tol = quality.BALANCE_TOLERANCE
    if not row["readable"]:
        return "not trusted", f"no readable .ZTS output ({row['status']}{': ' + row['read_error'] if row['read_error'] else ''})"
    reasons = []
    if row["n_days"] < full_days:
        reasons.append(f"crashed: output stops on {row['end']:%Y-%m-%d}, after {int(row['n_days'])} of {int(full_days)} days")
    err = row["max_balance_error"]
    if not row["has_out"]:
        reasons.append("no .OUT file, so no PRZM balance error")
    elif np.isnan(err):
        reasons.append("no PESTICIDE BALANCE ERROR lines in the .OUT file")
    elif np.isinf(err):
        reasons.append("PRZM balance error is not a number (NaN) in the .OUT file")
    elif err > tol:
        reasons.append(f"PRZM yearly balance error up to {err:.3g} kg/ha (limit {tol:g})")
    if reasons:
        return "not trusted", "; ".join(reasons)
    return "trusted", f"largest yearly PRZM balance error {err:.2g} kg/ha <= {tol:g}, full length"


def has_input_warning(t: pd.DataFrame) -> pd.Series:
    """True where the input-range check found something (not where it could not read the file)."""
    w = t["input_warnings"].fillna("").astype(str)
    return (w != "") & ~w.str.startswith("not checked")


def check_labelled_runs(folder: str | Path) -> tuple[pd.DataFrame, dict]:
    """Run our Task-1 checker on every labelled run and compare with the labels.

    Returns (one row per run, summary with the confusion table and the disagreements)."""
    folder = Path(folder)
    labels = read_labels(folder / LABEL_FILE)
    runs = run_folders(folder)
    checks = pd.DataFrame([check_run(p) for p in runs["path"]], index=runs.index)
    runs = pd.concat([runs, checks], axis=1)
    full_days = runs.loc[runs["readable"], "n_days"].max() if runs["readable"].any() else np.nan

    merged = labels.merge(runs, on=["nr", "variant"], how="outer", indicator=True)
    no_folder = merged[merged["_merge"] == "left_only"]
    no_label = merged[merged["_merge"] == "right_only"]
    t = merged[merged["_merge"] == "both"].drop(columns="_merge").copy()
    v = [verdict(r, full_days) for _, r in t.iterrows()]
    t["our_verdict"], t["reason"] = [x[0] for x in v], [x[1] for x in v]
    t["agrees"] = (t["our_verdict"] == "trusted") == (t["their_class"] == "plausible")
    t = t.sort_values("run_id").reset_index(drop=True)

    cols = [c for c in THEIR_ORDER if c in set(t["their_class"])] + \
           sorted(set(t["their_class"]) - set(THEIR_ORDER))
    conf = pd.crosstab(t["our_verdict"], t["their_class"]).reindex(index=OUR_ORDER, columns=cols, fill_value=0)
    dis = t[~t["agrees"]]
    summary = {
        "what": "our Task-1 checker (trust rule 'balance') against labels made by another group",
        "data_folder": folder.name,
        "trust_rule": "trusted = PRZM yearly pesticide balance error <= tolerance and not crashed",
        "balance_tolerance_kgha": quality.BALANCE_TOLERANCE,
        "agreement_means": "trusted <-> their 'plausible'; not trusted <-> any other class",
        "runs_compared": int(len(t)),
        "label_rows_without_run_folder": [f"{int(r.nr)} {r.substance} / {r.variant}" for r in no_folder.itertuples()],
        "run_folders_without_label": no_label["run_id"].tolist(),
        "full_length_days": None if np.isnan(full_days) else int(full_days),
        "their_classes": t["their_class"].value_counts().reindex(cols).astype(int).to_dict(),
        "our_verdicts": t["our_verdict"].value_counts().reindex(OUR_ORDER, fill_value=0).astype(int).to_dict(),
        "confusion_table": {v: {c: int(conf.loc[v, c]) for c in cols} for v in OUR_ORDER},
        "agreement": int(t["agrees"].sum()),
        "disagreements": [{"run_id": r.run_id, "their_class": r.their_class, "our_verdict": r.our_verdict,
                           "reason": r.reason} for r in dis.itertuples()],
        "information_only": {
            "decay_rule_unstable": {c: int(t.loc[t["their_class"] == c, "decay_rule_unstable"].fillna(False)
                                           .astype(bool).sum()) for c in cols},
            "runoff_exceeds_applied": int(t["runoff_exceeds_applied"].fillna(False).astype(bool).sum()),
            "runs_with_warm_up": int(t["clean_from"].notna().sum()),
            "warm_up_until": (pd.to_datetime(t["clean_from"]).mode().min().date().isoformat()
                              if t["clean_from"].notna().any() else None),
            "runs_with_input_warnings": {c: int((has_input_warning(t) & (t["their_class"] == c)).sum())
                                         for c in cols},
        },
        "sub_checks_used": ["PRZM yearly pesticide balance error (.OUT)", "run length (crashed or not, .ZTS)"],
        "sub_checks_skipped": SKIPPED_CHECKS,
    }
    return t, summary


def write_label_check(folder: str | Path, results: str | Path = "docs/results") -> dict:
    """check_labelled_runs, then write <results>/labelled_runs_check.json and .csv (no time series)."""
    t, summary = check_labelled_runs(folder)
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    out = t.assign(max_balance_error=t["max_balance_error"].map(lambda v: f"{v:.3g}"),
                   end=pd.to_datetime(t["end"]).dt.date)
    out[["run_id", "substance", "variant", "their_class", "their_balance_ratio", "our_verdict", "agrees",
         "max_balance_error", "n_days", "end", "decay_rule_unstable", "reason", "input_warnings"]].to_csv(results / OUT_CSV, index=False)
    (results / OUT_JSON).write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    return summary
