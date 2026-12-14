"""Command line: python -m runoffwatch [--dataset corrected|delivered|varied|dosecheck] <command> ...

Four data sets (see runoffwatch/paths.py):
  corrected  (default) the re-runs with the two corrected settings, in data/raw/runs_fixed/;
             results in data/interim_fixed/, data/processed/*_fixed.parquet, models/, docs/results/,
             docs/figures/; audit trusts a run when PRZM's own balance error is small
  delivered  the simulations as delivered, in data/raw/runs/ (two wrong settings);
             results in data/interim/, data/processed/, models/delivered/, docs/results/delivered/,
             docs/figures/delivered/; audit uses the envelope rule
  varied     copies of the corrected runs with varied spray dates and doses, in data/raw/runs_varied/;
             its feature table also holds the corrected runs; results in data/interim_varied/,
             models/varied/, docs/results/varied/, docs/figures/varied/
  dosecheck  a test only: copies of 500 fields with a dose the models have not seen (0.6 kg/ha), in
             data/raw/runs_dosecheck/; made with `--dataset dosecheck rerun`, scored with `check`;
             results in docs/results/varied/dose_check/; train, lstm, design and france are refused
A path given on the command line always wins over the data set's default.

Commands (run in this order):
  extract    unpack the .7z archives          -> data/raw/runs/ (always the delivered data)
  rerun      run PRZM again on your Windows PC with the two corrected settings -> data/raw/runs_fixed/
             with --variants N: N extra copies per field with varied spray dates and dose -> data/raw/runs_varied/
  add-weather  put each field's weather file into the folders made by rerun --variants
  inventory  what differs between the runs?   -> <interim>/inventory_*.csv
  qc         quality-check every run          -> <interim>/runs_qc.csv (+ daily parquet)
  audit      Task 1: which results are trusted -> <interim>/run_quality.csv, <results>, <figures>
  features   one row per rain day             -> <features> parquet
  train      Tasks 2+3: surrogate + classifier -> <models>, <results>, <figures>
  lstm       second surrogate (LSTM) compared with the trees (needs PyTorch)
  france     surrogate on 46 years of Agri4Cast weather for France -> <results>/france_*.csv
  calendar   risk calendar with the high-loss limit as a share of the dose -> <results>/risk_by_*_share_of_dose.csv
  check      score the FROZEN models on runs they were not trained on -> <results>/new_runs_check.json
  whatif     spray-day comparison from a weather file; uses the same models as the app (models/varied if it
             exists, else models/) unless --models or --dataset is given
  design     run files for new simulations (spray date, dose, substance); nothing is uploaded
  run        analyse a single run folder (tables + plots)
  spraycheck how often is the app's spray-day verdict (OK / Caution / Avoid) wrong? scored against PRZM's own
             verdict on past sprayings -> <results>/spray_verdict_check.json and .csv (trains nothing)
  labelcheck Task 1 on runs labelled by another group: our verdict vs theirs -> <results>/labelled_runs_check.*
  inputcheck input-range check of .inp files (Henry constant, curve numbers, reference moisture, fixed FOCUS
             values); prints warnings with their FOCUS source, optional CSV with --out (changes no verdict)
  hurdle     a test only: the current runoff model vs a hurdle (two-part) model, retrained in every fold of
             `train --cv` -> <results>/hurdle_check.json and hurdle_check_by_year.csv (saves no model)
"""

import argparse
import re
import logging
from pathlib import Path

from .paths import DATASETS, DEFAULT_DATASET

# per sub-command: argument name -> key in paths.DATASETS. Arguments left at None are filled from the
# chosen data set. The keys without a command-line option are only set on the namespace.
DATASET_ARGS = {
    "inventory": {"runs": "runs", "out": "interim"},
    "qc": {"runs": "runs", "out": "interim"},
    "audit": {"runs": "runs", "interim": "interim", "trust": "trust", "results": "results", "figures": "figures"},
    "features": {"interim": "features_from", "out": "features"},
    "train": {"features": "features", "models": "models", "results": "results", "figures": "figures"},
    "lstm": {"interim": "interim", "features": "features", "models": "models", "results": "results",
             "figures": "figures"},
    "design": {"interim": "interim", "runs": "runs"},
    "france": {"interim": "fields_interim", "features": "features", "models": "models", "out": "france_out",
               "results": "results", "figures": "figures"},
    "whatif": {"models": "models"},
    "check": {"features": "features", "models": "models", "results": "results"},
    "calendar": {"features": "features", "results": "results"},
    "spraycheck": {"features": "features", "models": "models", "results": "results", "interim": "features_from"},
    "hurdle": {"features": "features", "results": "results"},
}
TEST_ONLY_REFUSED = ("train", "lstm", "design", "france", "calendar", "hurdle")     # commands a test-only data set must never run
DS = " (default: from --dataset)"


# --------------------------------------------------------------------------- #
# Argument types: a wrong value gives a one-line message from argparse, not a traceback
# --------------------------------------------------------------------------- #
def positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, not {v}")
    return v


def positive_float(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if not (v > 0 and v != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a number above 0, not {text}")
    return v


def share(text: str) -> float:
    """A share above 0 and at most 1, for example 0.2."""
    v = positive_float(text)
    if v > 1:
        raise argparse.ArgumentTypeError(f"must be a share between 0 and 1 (for example 0.2), not {text}")
    return v


def iso_date(text: str) -> str:
    """A date written YYYY-MM-DD (kept as text; checked here)."""
    from datetime import date
    try:
        date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a date written YYYY-MM-DD, for example 2026-03-01") from None
    return text


def day_month(text: str) -> str:
    """A day of the year written day.month, for example 01.03 or 15.10."""
    m = re.fullmatch(r"(\d{1,2})\.(\d{1,2})", text.strip())
    if not m:
        raise argparse.ArgumentTypeError(f"'{text}' is not written day.month, for example 01.03 or 15.10")
    from datetime import date
    try:
        date(2001, int(m.group(2)), int(m.group(1)))        # 2001: not a leap year, so 29.02 is refused
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a day of the year (day.month, 29.02 is not allowed)") from None
    return f"{int(m.group(1)):02d}.{int(m.group(2)):02d}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="runoffwatch", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true", help="show every per-run warning")
    p.add_argument("--dataset", choices=sorted(DATASETS), default=None,
                   help=f"which simulations to work on (default: {DEFAULT_DATASET}); paths given explicitly still win")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="unpack archives")
    e.add_argument("--archives", default="data/raw/archives")
    e.add_argument("--out", default="data/raw/runs")

    i = sub.add_parser("inventory", help="find what differs between runs")
    i.add_argument("--runs", default=None, help="run folders" + DS)
    i.add_argument("--out", default=None, help="interim folder" + DS)

    q = sub.add_parser("qc", help="quality-check every run")
    q.add_argument("--runs", default=None, help="run folders" + DS)
    q.add_argument("--out", default=None, help="interim folder" + DS)
    q.add_argument("--no-daily", action="store_true", help="skip writing daily parquet files")
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--limit", type=int, help="only the first N runs (for a quick test)")

    au = sub.add_parser("audit", help="Task 1: which results can be trusted? (needs inventory + qc)")
    au.add_argument("--runs", default=None, help="run folders" + DS)
    au.add_argument("--interim", default=None, help="interim folder" + DS)
    au.add_argument("--trust", choices=["envelope", "balance"], default=None,
                    help="rule that decides which pesticide results are trusted" + DS)

    fe = sub.add_parser("features", help="build the feature table (needs audit)")
    fe.add_argument("--interim", default=None, nargs="+", help="one or more interim folders" + DS)
    fe.add_argument("--out", default=None, help="feature table" + DS)

    tr = sub.add_parser("train", help="Tasks 2+3: train and evaluate surrogate and classifier")
    tr.add_argument("--features", default=None, help="feature table" + DS)
    tr.add_argument("--models", default=None, help="model folder" + DS)
    tr.add_argument("--rounds", type=int, default=1500)
    tr.add_argument("--cv", action="store_true",
                    help="instead of training the final models: leave-one-year-out evaluation (slow)")

    ls = sub.add_parser("lstm", help="train an LSTM surrogate and compare it with the tree surrogate (needs PyTorch)")
    ls.add_argument("--interim", default=None, help="interim folder" + DS)
    ls.add_argument("--features", default=None, help="feature table" + DS)
    ls.add_argument("--epochs", type=int, default=20)
    ls.add_argument("--limit", type=int, help="only the first N runs (quick test)")

    de = sub.add_parser("design", help="write run files for NEW simulations (nothing is uploaded)")
    de.add_argument("--n", type=int, default=2000, help="number of new runs with varied spray date, dose and substance")
    de.add_argument("--controls", type=int, default=200, help="existing runs repeated with only the Henry constant changed")
    de.add_argument("--henry", type=float, default=None, help="Henry constant for all new runs (default: see design.py)")
    de.add_argument("--seed", type=int, default=1)
    de.add_argument("--name", default="rw_exp1", help="prefix of the task archives; must be new for every submission")
    de.add_argument("--out", default="data/design/exp1")
    de.add_argument("--interim", default=None, help="interim folder with run_quality.csv" + DS)
    de.add_argument("--runs", default=None, help="run folders to copy from" + DS)
    de.add_argument("--weather-dir", help="folder with the original MARS weather CSVs (<met_hash>.csv), if you have them")
    de.add_argument("--overwrite", action="store_true")

    fr = sub.add_parser("france", help="run the surrogate on the 1979-2024 Agri4Cast weather for France")
    fr.add_argument("--weather", default="data/raw/france_weather/france_weather.parquet",
                    help="the Agri4Cast table (france_weather_1979_2024.csv, or a parquet copy)")
    fr.add_argument("--limit", type=int, help="only the first N fields (quick test)")
    fr.add_argument("--spray", type=day_month, default="01.03", help="spray day of every year, day.month (default: 01.03)")
    fr.add_argument("--dose", type=positive_float, default=None, help="dose in kg/ha (default: 2.4)")
    fr.add_argument("--scenario", default=None, metavar="NAME",
                    help="keep this run apart from the standard one: results and figures go to a sub-folder NAME, "
                         "the field-year table gets _NAME in its file name (for example: --spray 15.10 --scenario autumn)")

    wi = sub.add_parser("whatif", help="compare spray days for a weather table (same models as the app)")
    wi.add_argument("--weather", help="CSV with date, rain_mm, temp_c[, pan_evap_mm]; omit for a made-up example")
    wi.add_argument("--first-day", type=iso_date, help="first candidate spray day (YYYY-MM-DD); default: day 31 of the table")
    wi.add_argument("--candidates", type=positive_int, default=7, help="number of consecutive candidate days (default: 7)")
    wi.add_argument("--horizon", type=positive_int, default=14,
                    help="days after the spray day to add up; the spray day counts too, so 14 adds up 15 days (default: 14)")
    wi.add_argument("--models", default=None,
                    help="model folder (default: the app's models, models/varied if it exists, else models/; "
                         "with --dataset: that data set's models)")
    wi.add_argument("--dose", type=positive_float, default=None,
                    help="dose in kg/ha; must lie within the doses the models were trained on "
                         "(default: 2.4 if inside that range, else the highest trained dose)")

    aw = sub.add_parser("add-weather", help="put each field's weather file into result folders that came without it")
    aw.add_argument("--runs", default=None,
                    help="result folders made by `rerun --variants` (default: data/raw/runs_varied, or from a test-only --dataset)")
    aw.add_argument("--source", default="data/raw/runs", help="the original run folders, which hold the weather files")

    rr = sub.add_parser("rerun", help="run PRZM again on Windows with corrected Henry constant and moisture setting")
    rr.add_argument("--exe", required=True, help=r"path to WINPRZM.exe, e.g. C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe")
    rr.add_argument("--runs", default="data/raw/runs", help="folder with the original run folders")
    rr.add_argument("--out", default=None,
                    help="where the new results go (default: data/raw/runs_fixed, or data/raw/runs_varied with --variants)")
    rr.add_argument("--work", default=r"C:\Temp\rr", help="short scratch folder; PRZM cannot handle long paths")
    rr.add_argument("--henry", default=None, help="Henry constant, at most 8 characters (default: 0.37E-06); 'keep' = unchanged")
    rr.add_argument("--moisture-ref", default=None, help="reference soil moisture (default: 1); 'keep' = unchanged")
    rr.add_argument("--workers", type=int, default=4, help="PRZM runs at the same time")
    rr.add_argument("--limit", type=int, help="only the first N folders (for a quick test)")
    rr.add_argument("--retry-failed", action="store_true", help="also retry folders where PRZM reported an error last time")
    rr.add_argument("--variants", type=int, default=None,
                    help="extra copies per field with varied spray dates and dose (default 0 = plain re-run)")
    rr.add_argument("--spray-windows", default=None,
                    help="spray windows for the copies, day.month-day.month, comma separated (default: 15.02-30.04,01.10-30.11)")
    rr.add_argument("--doses", default=None, help="doses in kg/ha for the copies, comma separated (default: 0.24,1.20,2.40)")
    rr.add_argument("--seed", type=int, default=None, help="number that fixes the random spray dates (default 1)")
    rr.add_argument("--sample", type=int, default=None,
                    help="only this many fields, spread evenly over all fields (default: all)")
    rr.add_argument("--fields-from", default=None,
                    help="only fields with a finished result in this folder (default with --variants: data/raw/runs_fixed if it exists)")

    ck = sub.add_parser("check", help="score the frozen models on runs they were not trained on (trains nothing)")
    ck.add_argument("--features", default=None, help="feature table of the new runs" + DS)
    ck.add_argument("--models", default=None, help="frozen model folder" + DS)
    ck.add_argument("--results", default=None, help="where the result files go" + DS)

    ca = sub.add_parser("calendar", help="risk calendar with the high-loss limit as a share of the dose (trains nothing)")
    ca.add_argument("--features", default=None, help="feature table" + DS)
    ca.add_argument("--results", default=None, help="where the two tables go" + DS)

    sc = sub.add_parser("spraycheck", help="score the app's spray-day verdict against PRZM's own verdict (trains nothing)")
    sc.add_argument("--predictions", default=None,
                    help="predictions to score (default: <features stem>_check_predictions.parquet for a test-only "
                         "data set, else <features stem>_cv_predictions.parquet, both next to the feature table)")
    sc.add_argument("--features", default=None, help="feature table the predictions were made from" + DS)
    sc.add_argument("--models", default=None, help="model folder; only its meta.json is read (spray season)" + DS)
    sc.add_argument("--results", default=None, help="where the two result files go" + DS)
    sc.add_argument("--interim", default=None, nargs="+",
                    help="interim folder(s) with the daily files, for the dry-day check" + DS)

    lc = sub.add_parser("labelcheck", help="Task 1 on runs someone else labelled: compare our verdict with their labels")
    lc.add_argument("folder", help="folder with laeufe_uebersicht.csv and ergebnisse/<Nr>_<substance>/<variant>/")
    lc.add_argument("--results", default="docs/results", help="where the two result files go (default: %(default)s)")

    ic = sub.add_parser("inputcheck", help="warn about .inp settings outside known-safe or FOCUS values (information only)")
    ic.add_argument("target", help="one .inp file, or a folder searched for .inp files")
    ic.add_argument("--out", default=None, help="write one row per file to this CSV file (default: print only)")

    hu = sub.add_parser("hurdle", help="test a hurdle (two-part) runoff model against the current one (saves no model)")
    hu.add_argument("--features", default=None, help="feature table" + DS)
    hu.add_argument("--results", default=None, help="where the two result files go" + DS)
    hu.add_argument("--years", type=int, nargs="+", default=None, metavar="YEAR",
                    help="only these held-out years, for a quick trial (default: all, as in `train --cv`)")
    hu.add_argument("--sample", type=share, default=None,
                    help="use only this share of the fields, for a quick trial, for example 0.2 (default: all)")
    hu.add_argument("--rounds", type=positive_int, default=1500, help="most trees per model (default: %(default)s)")
    hu.add_argument("--threshold", type=positive_float, default=None,
                    help="a day has runoff above this many mm (default: 0.01)")

    r = sub.add_parser("run", help="analyse one run folder")
    r.add_argument("folder")
    r.add_argument("--out", default="reports")

    return p


RERUN_OUT = "data/raw/runs_fixed"            # plain re-run: one corrected run per field
RERUN_VARIED_OUT = "data/raw/runs_varied"    # re-run with --variants: varied spray dates and dose


def resolve_paths(a: argparse.Namespace) -> argparse.Namespace:
    """Fill every path left at None with the chosen data set's default (in place; also returned).

    `whatif` without --models and without --dataset uses the models of the app (appdata.model_set).
    """
    dataset_given = getattr(a, "dataset", None) is not None
    if not dataset_given:
        a.dataset = DEFAULT_DATASET
    paths = DATASETS[a.dataset]
    if a.cmd == "whatif" and a.models is None and not dataset_given:
        from .appdata import model_set
        a.models = Path(model_set()["models"]).as_posix()
    for arg, key in DATASET_ARGS.get(a.cmd, {}).items():
        if getattr(a, arg, None) is None:
            setattr(a, arg, paths[key])
    if a.cmd == "france" and a.scenario:      # a second spraying must not overwrite the standard run
        if not re.fullmatch(r"[A-Za-z0-9_-]+", a.scenario):
            raise SystemExit("--scenario: use only letters, digits, - and _")
        a.results, a.figures = str(Path(a.results) / a.scenario), str(Path(a.figures) / a.scenario)
        out = Path(a.out)
        a.out = str(out.with_name(f"{out.stem}_{a.scenario}{out.suffix}"))
    if a.cmd == "spraycheck" and a.predictions is None:
        a.predictions = predictions_default(a.features, bool(paths.get("test_only")))
    if paths.get("test_only") and a.cmd in TEST_ONLY_REFUSED:
        raise SystemExit(f"The data set '{a.dataset}' is only for testing the frozen models. `{a.cmd}` is refused; "
                         "use `check`.")
    if a.cmd == "add-weather" and a.runs is None:
        a.runs = paths["runs"] if paths.get("test_only") else RERUN_VARIED_OUT
    if a.cmd == "rerun":           # always starts from the delivered folder; the target depends on the kind of re-run
        preset = paths.get("rerun", {})          # a test-only data set fixes which copies are made
        for key, default in (("variants", 0), ("doses", None), ("seed", 1), ("sample", None)):
            if getattr(a, key) is None:
                setattr(a, key, preset.get(key, default))
        if a.out is None:
            a.out = paths["runs"] if paths.get("test_only") else (RERUN_VARIED_OUT if a.variants else RERUN_OUT)
        if a.variants and a.fields_from is None and Path(RERUN_OUT).is_dir():
            a.fields_from = RERUN_OUT
    return a


def predictions_default(features: str, test_only: bool) -> str:
    """The prediction file next to the feature table: that of `check` for a test-only data set, else of `train --cv`."""
    f = Path(features)
    return f.with_name(f"{f.stem}_{'check' if test_only else 'cv'}_predictions.parquet").as_posix()


def spraycheck_inputs(a: argparse.Namespace) -> None:
    """SystemExit naming the command that makes the first missing input of `spraycheck`."""
    ds, test_only = a.dataset, bool(DATASETS[a.dataset].get("test_only"))
    makers = [
        (a.features, f"the feature table: make it with `python -m runoffwatch --dataset {ds} features`"),
        (str(Path(a.models) / "meta.json"),
         "the models' meta.json: " + ("this data set tests the frozen varied models; they come from "
                                      "`python -m runoffwatch --dataset varied train`" if test_only else
                                      f"make it with `python -m runoffwatch --dataset {ds} train`")),
        (a.predictions, "the predictions: make them with " + (f"`python -m runoffwatch --dataset {ds} check`"
                                                              if test_only else
                                                              f"`python -m runoffwatch --dataset {ds} train --cv`")),
    ]
    for path, what in makers:
        if not Path(path).is_file():
            raise SystemExit(f"runoffwatch spraycheck: not found: {path}. This is {what}.")


def parse_args(argv=None) -> argparse.Namespace:
    return resolve_paths(build_parser().parse_args(argv))


def main(argv=None) -> int:
    """Run one command. Wrong input (a missing file, a value the command cannot use) ends with a plain message."""
    a = parse_args(argv)
    try:
        return _run(a)
    except FileNotFoundError as e:
        raise SystemExit(f"runoffwatch {a.cmd}: not found: {_plain(e)}") from None
    except ValueError as e:
        raise SystemExit(f"runoffwatch {a.cmd}: {_plain(e)}") from None


def _plain(e: BaseException) -> str:
    """The message of an error without the error number: '[Errno 2] No such file or directory: 'x'' -> 'x'."""
    if isinstance(e, OSError) and e.filename is not None:
        return str(e.filename)
    return re.sub(r"^\[Errno \d+\]\s*", "", str(e))


def _run(a: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from . import batch

    if a.cmd == "extract":
        for d in batch.extract_archives(a.archives, a.out):
            print(d)
    elif a.cmd == "inventory":
        per_run, varying = batch.inventory(batch.find_runs(a.runs))
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        per_run.to_csv(out / "inventory_runs.csv", index=False)
        varying.to_csv(out / "inventory_varying_inp_lines.csv", index=False)
        print(f"\nruns: {len(per_run)}")
        print(f"distinct weather files: {per_run['met_hash'].nunique()}")
        print(f"distinct .inp files:    {per_run['inp_hash'].nunique()}")
        print(f".inp lines that vary:   {len(varying)}")
        if len(varying):
            print(varying.head(20).to_string(index=False))
    elif a.cmd == "qc":
        runs = batch.find_runs(a.runs)[: a.limit]
        out = Path(a.out)
        qc = batch.qc_all(runs, out / "runs_qc.csv", None if a.no_daily else out / "daily", a.workers,
                          quiet=not a.verbose)
        ok = qc[qc["read_ok"]]
        print(f"\nruns checked: {len(qc)} | read errors: {(~qc['read_ok']).sum()} | "
              f"unstable: {int(ok['unstable'].sum())} | with log errors: {int((ok['n_log_errors'] > 0).sum())}")
        print(f"summary written to {out / 'runs_qc.csv'}")
    elif a.cmd == "rerun":
        from . import rerun
        pick = lambda v, default: default if v is None else (None if v == "keep" else v)
        split = lambda text, default: default if text is None else tuple(x.strip() for x in text.split(",") if x.strip())
        recs = rerun.rerun_all(a.runs, a.out, a.exe, a.work, henry=pick(a.henry, rerun.HENRY_FIXED),
                               moisture_ref=pick(a.moisture_ref, rerun.MOISTURE_REF_FIXED), workers=a.workers, limit=a.limit,
                               retry_failed=a.retry_failed, variants=a.variants,
                               windows=split(a.spray_windows, rerun.DEFAULT_WINDOWS),
                               doses=split(a.doses, rerun.DEFAULT_DOSES), seed=a.seed, fields_from=a.fields_from,
                               sample=a.sample)
        if a.variants:
            print(f"spray plan: {Path(a.out) / 'rerun_plan.csv'}")
        counts = {}
        for rec in recs:
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        print(f"\nruns started now: {len(recs)} {counts}")
        print(f"results in {a.out} | log: {Path(a.out) / 'rerun_log.csv'}")
        print("ok = finished | przm_error = PRZM cannot calculate this field | empty, failed, timeout = see the log")
    elif a.cmd == "audit":
        from .quality import audit
        s = audit(a.runs, a.interim, results=a.results, figures=a.figures, trust=a.trust)
        print(f"\nfolders: {s['folders']} {s['status_counts']}")
        print(f"readable runs: {s['readable_runs']} | above the envelope: {s['envelope_rule_bad_runs']} | "
              f"balance error above tolerance: {s['runs_with_balance_error_above_tolerance']}")
        print(f"trust rule: {s['trust_rule']} | trusted runs: {s['trusted_runs']} | "
              f"trusted pesticide data: {s['clean_run_years']:.0f} of {s['total_run_years']:.0f} run-years")
        print(f"details: {Path(a.interim) / 'run_quality.csv'}, {Path(a.results) / 'quality_summary.json'}, "
              f"{Path(a.figures) / 'q*.png'}")
    elif a.cmd == "add-weather":
        n = batch.add_weather(a.runs, a.source)
        print(f"weather file added to {n} result folders under {a.runs}")
    elif a.cmd == "features":
        from .features import build_feature_table
        t = build_feature_table(a.interim, a.out)
        print(f"\n{len(t):,} rain-day rows written to {a.out}")
    elif a.cmd == "train":
        import json
        from .models import frozen_state, train_all, yearly_cv
        if not a.cv and frozen_state(a.models) is not None:
            raise SystemExit(f"The models in {a.models} are frozen (models/FROZEN.json): a test on new runs is only honest "
                             "if they stay as they are. To train anyway, write to another folder with --models, or take "
                             "this folder out of models/FROZEN.json on purpose.")
        if a.cv:
            print(json.dumps(yearly_cv(a.features, results=a.results, figures=a.figures, rounds=a.rounds), indent=2))
            print(f"per year: {Path(a.results) / 'cv_by_year.csv'} | "
                  f"figure: {Path(a.figures) / 'm7_scores_by_held_out_year.png'}")
            return 0
        m = train_all(a.features, a.models, results=a.results, figures=a.figures, rounds=a.rounds)
        print(json.dumps({k: m[k] for k in ("split", "runoff", "loss", "high_loss")}, indent=2))
        print(f"models in {a.models} | metrics in {Path(a.results) / 'model_metrics.json'} | "
              f"figures in {Path(a.figures) / 'm*.png'}")
    elif a.cmd == "lstm":
        import json
        from .lstm import train_and_compare
        m = train_and_compare(a.interim, a.features, model_dir=a.models, results=a.results, figures=a.figures,
                              epochs=a.epochs, limit=a.limit)
        print(json.dumps({k: m[k] for k in ("rows_compared", "epochs_run", "train_minutes", "lstm", "trees")}, indent=2))
        print(f"details: {Path(a.results) / 'lstm_vs_trees.json'} | figure: {Path(a.figures) / 'm8_lstm_vs_trees.png'}")
    elif a.cmd == "design":
        import pandas as pd
        from . import design as dz
        rq = pd.read_csv(Path(a.interim) / "run_quality.csv", index_col="run", dtype={"met_hash": str}, low_memory=False)
        kw = {} if a.henry is None else {"henry": a.henry}
        d = dz.make_design(rq, a.n, a.seed, n_controls=a.controls, weather_dir=a.weather_dir, **kw)
        info = dz.write_design(d, a.out, a.runs, a.weather_dir, name=a.name, overwrite=a.overwrite)
        print(dz.readme_text(d, n_archives=len(info["archives"])))
        print(f"written to {a.out}: {len(d)} run files, {len(info['archives'])} task archive(s). Nothing was uploaded.")
    elif a.cmd == "france":
        import json
        from .longrun import run_france
        day, month = (int(x) for x in a.spray.split("."))      # checked by day_month
        extra = {} if a.dose is None else {"rate_kgha": a.dose}
        m = run_france(a.weather, interim=a.interim, features_path=a.features, model_dir=a.models, out_path=a.out,
                       results=a.results, figures=a.figures, limit=a.limit, app_day=day, app_month=month, **extra)
        print(json.dumps(m, indent=2))
        res, fig = Path(a.results), Path(a.figures)
        print(f"per year: {res / 'france_by_year.csv'} | per grid cell: {res / 'france_by_grid.csv'} | "
              f"figures: {fig / 'f1_france_by_year.png'}, {fig / 'f2_france_map.png'} | field-years: {a.out}")
    elif a.cmd == "whatif":
        import pandas as pd
        from .appdata import default_dose, trained_doses
        from .models import load_models
        from .whatif import compare_spray_days, example_weather, prepare_weather
        models = load_models(a.models)
        doses = trained_doses(models["meta"])
        if a.dose is None:
            a.dose = default_dose(doses)
        elif not doses[0] - 1e-9 <= a.dose <= doses[-1] + 1e-9:       # as in the app: only doses the models know
            known = f"one dose only, {doses[0]:g} kg/ha" if len(doses) == 1 else f"doses from {doses[0]:g} to {doses[-1]:g} kg/ha"
            raise SystemExit(f"runoffwatch whatif: the dose {a.dose:g} kg/ha is outside what the models in {a.models} "
                             f"were trained on ({known}).")
        w = prepare_weather(pd.read_csv(a.weather) if a.weather else example_weather())
        first = pd.Timestamp(a.first_day) if a.first_day else w.index[min(30, len(w) - 2)]
        cands = [d for d in pd.date_range(first, periods=a.candidates) if d in w.index]
        if not cands:
            raise SystemExit(f"runoffwatch whatif: no candidate spray day lies inside the weather table "
                             f"({w.index[0].date()} to {w.index[-1].date()}). Choose --first-day inside it.")
        print(f"models: {a.models}")
        table = compare_spray_days(w, cands, a.horizon, models=models, rate_kgha=a.dose)
        print(table.to_string(index=False))
        ranked = table[table["rank"].notna()].sort_values("predicted_loss_gha")
        if len(ranked):
            best = ranked.iloc[0]
            print(f"\nLowest predicted loss: spray on {best.spray_date} ({best.predicted_loss_gha} g/ha on the spray day and "
                  f"the {a.horizon} days after it, {a.horizon + 1} days in all).")
        for note in table.attrs["notes"]:
            print("NOTE:", note)
        print(f"Dose: {a.dose:g} kg/ha. Valid only for Flufenacet on winter cereals, and for spray dates and doses "
              "like those in the training runs (see docs/MODEL_REPORT.md).")
    elif a.cmd == "check":
        import json
        from .models import score_new_runs
        paths = DATASETS[a.dataset]
        try:
            m = score_new_runs(a.features, a.models, a.results, compare_with=paths.get("compare_with"),
                               what_is_new=paths.get("what_is_new", ""))
        except RuntimeError as e:
            raise SystemExit(str(e)) from None
        except FileNotFoundError as e:
            raise SystemExit(f"Not found: {e}. `check` needs the feature table of the new runs and the frozen models. "
                             "Run the steps before it first: rerun, add-weather, inventory, qc, audit, features.") from None
        want = m["expected_from_year_by_year_test"] or {}
        print(f"\nfrozen models: {a.models} (frozen on {m['models']['frozen_on']}) | runs: {m['runs']} | "
              f"doses: {m['doses_kgha']} kg/ha, new to the models: {m['doses_not_in_training']}")
        print(f"what is new: {m['what_is_new'] or 'not stated'}")
        print(f"{'score':40s}{'new runs':>10s}{'year-by-year test':>20s}")
        for key, name in (("runoff_r2", "runoff R2"), ("loss_r2", "pesticide loss R2"),
                          ("loss_total_pred_over_true", "total loss, copy / PRZM")):
            show = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"{name:40s}{show(m['pooled'][key]):>10s}{show(want.get(key)):>20s}")
        for pct, v in m["alarm_by_share_of_dose"].items():
            e = (want.get("alarm_by_share_of_dose") or {}).get(pct, {})
            pr = lambda d: "n/a" if d.get("precision") is None or d.get("recall") is None else f"{100 * d['precision']:.0f}/{100 * d['recall']:.0f} %"  # noqa: E731
            print(f"{'alarm at ' + pct + ' % of dose, right/found':40s}{pr(v):>10s}{pr(e):>20s}   ({v['high_loss_days']} high-loss days)")
        print(f"details: {Path(a.results) / 'new_runs_check.json'}, {Path(a.results) / 'new_runs_check_by_year.csv'}")
    elif a.cmd == "calendar":
        from .models import RISK_FILES, write_risk_tables
        tables = write_risk_tables(a.features, a.results)
        grid = tables["by_rain_and_time"]
        print(f"limits: {sorted(grid['limit_pct'].unique())} % of the dose | sprayed: {sorted(grid['sprayed'].unique())} | "
              f"rain days: {int(grid[(grid['limit_pct'] == grid['limit_pct'].min()) & (grid['sprayed'] == 'all')]['rain_days'].sum()):,}")
        print("written: " + ", ".join(str(Path(a.results) / f) for f in RISK_FILES.values()))
    elif a.cmd == "spraycheck":
        from .spraycheck import OUT_CSV, OUT_JSON, summary_lines, write_spray_check
        spraycheck_inputs(a)
        m = write_spray_check(a.predictions, a.features, a.models, a.results, a.interim)
        print("\n" + "\n".join(summary_lines(m)))
        print(f"details: {Path(a.results) / OUT_JSON}, {Path(a.results) / OUT_CSV} ({m['seconds']:.0f} s)")
    elif a.cmd == "labelcheck":
        import pandas as pd
        from .labelcheck import OUT_CSV, OUT_JSON, write_label_check
        try:
            m = write_label_check(a.folder, a.results)
        except FileNotFoundError as e:
            raise SystemExit(f"Not found: {e}. Give the folder that holds laeufe_uebersicht.csv.") from None
        print(f"\nruns compared: {m['runs_compared']} | agree: {m['agreement']} | disagree: {len(m['disagreements'])}")
        print(pd.DataFrame(m["confusion_table"]).T.to_string())
        for d in m["disagreements"]:
            print(f"  {d['run_id']}: theirs {d['their_class']}, ours {d['our_verdict']} - {d['reason']}")
        print("skipped: " + "; ".join(m["sub_checks_skipped"]))
        print(f"details: {Path(a.results) / OUT_JSON}, {Path(a.results) / OUT_CSV}")
    elif a.cmd == "inputcheck":
        from .inputcheck import check_inputs
        t = check_inputs(a.target)
        for r in t.itertuples():
            if not r.readable:
                print(f"{r.path}: {r.note}")
            elif r.n_warnings:
                print(f"{r.path}:")
                for w in r.warnings.split(" | "):
                    print(f"  - {w}")
        n_read = int(t["readable"].sum()) if len(t) else 0
        print(f"\n.inp files: {len(t)} | checked: {n_read} | with warnings: {int((t['n_warnings'] > 0).sum())} | "
              f"not readable: {len(t) - n_read}")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            t.to_csv(a.out, index=False)
            print(f"details: {a.out}")
    elif a.cmd == "hurdle":
        from .hurdle import OUT_CSV, OUT_JSON, THRESHOLD_MM, hurdle_cv, summary_lines
        if not Path(a.features).is_file():
            raise SystemExit(f"runoffwatch hurdle: not found: {a.features}. This is the feature table: build it with "
                             f"`python -m runoffwatch --dataset {a.dataset} inventory`, then `qc`, `audit` and "
                             "`features` (same --dataset).")
        m = hurdle_cv(a.features, a.results, years=a.years, sample=a.sample, rounds=a.rounds,
                      threshold_mm=THRESHOLD_MM if a.threshold is None else a.threshold, progress=lambda s: print(s, flush=True))
        print("\n" + "\n".join(summary_lines(m)))
        print(f"details: {Path(a.results) / OUT_JSON}, {Path(a.results) / OUT_CSV} ({m['total_minutes']:.1f} min)")
    elif a.cmd == "run":
        from .report import analyze_run
        analyze_run(a.folder, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
