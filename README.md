# RunoffWatch

A fast machine-learning **surrogate of the PRZM pesticide model**: from daily
weather and soil it predicts how much pesticide is washed off a field after
spraying, and a small **spray-day advisor** uses it to compare spray days.

Course project, ETX8 Landscape modelling, RPTU Kaiserslautern-Landau.

## The project in ten minutes

**What it is.** PRZM is a simulator from the US Environmental Protection Agency that is used in
the EU (FOCUS) to compute, day by day, how much water and pesticide run off a field after rain.
We were given about 10,000 PRZM runs for real fields in France. We trained a machine-learning copy
(a "surrogate") that gives almost the same daily answers about 60 times faster, and built a small
app on top of it that tells a farmer on which day spraying loses the least pesticide.

**The four tasks and their results.**

| Task | Result in one line |
|---|---|
| **Task 1.** Find the broken simulations | Two PRZM settings in the delivered runs were wrong (Henry constant, reference soil moisture); all fields were re-run with corrected settings, and 5,609 fields have a full, trusted ten-year result |
| **Task 2.** High-loss days and what drives them | At a limit of 0.1 % of the dose the copy finds 91.9 % of the high-loss days, and 91.6 % of its alarms are real; autumn spraying loses about 5 times more on average (2 to 8 times, depending on the half-month) |
| **Task 3.** The fast copy (surrogate) | Daily pesticide loss R² 0.965 on years it never saw; about 60 times faster than PRZM |
| **Task 4.** The spray-day advisor | A seven-tab app; the first tab gets the weather forecast itself and says "spray today" or "wait" |

**Headline numbers** (each year 1991-1999 left out of training once and used as the test year):

| | Varied dates and doses | 1 March only |
|---|---|---|
| Runoff water, daily R² | 0.986 | 0.986 |
| Pesticide loss, daily R² | 0.965 | 0.948 |
| Sum of all loss, copy / PRZM (range over years) | 0.985 (0.950-1.082) | 0.948 (0.831-1.086) |
| Alarms that are real / high-loss days found (limit 0.1 % of the dose) | 91.6 % / 91.9 % | 88.2 % / 91.3 % |
| Pesticide loss R² at 0.6 kg/ha, a dose the models never saw | 0.980 | - |

- **R²** says how close the copy is to PRZM: 1 is a perfect copy, 0 is no better than always
  guessing the average.
- A **high-loss day** is a rain day on which the field loses at least 0.1 % of the sprayed dose.
  The 0.1 % is our own starting value, not an official limit; the app lets you change it.
- **Varied dates and doses**: the models the app uses. They learned from runs sprayed on many days
  in spring (15 Feb - 30 Apr) and autumn (1 Oct - 30 Nov) with 0.24, 1.2 or 2.4 kg/ha, plus the
  runs sprayed on 1 March. **1 March only**: the earlier models, which saw only runs sprayed on
  1 March with 2.4 kg/ha. Sources: `docs/results/varied/cv_summary.json`,
  `docs/results/cv_summary.json`, `docs/results/varied/dose_check/new_runs_check.json`.

**The app.** Start it with `streamlit run app.py` (install first, see Part A below).

![The first tab of the app, "Should I spray?"](docs/figures/app_screenshot.png)

*The first tab, "Should I spray?". The picture was made with made-up weather, not a real forecast.*

> **State on 8 Dec 2026**
> - The app has seven tabs: "Should I spray?", "Pick a spray day", "Risk calendar", "Is the copy
>   right?", "Spring or autumn?", "45 years of weather", "About".
> - A high-loss day is set as a share of the dose (start value 0.1 %), no longer as a fixed g/ha.
> - The saved models were frozen on 26 Nov 2026 (`models/FROZEN.json`), so later tests on new runs
>   are honest.
> - The check at 0.6 kg/ha, a dose the models never saw, passed: loss R² 0.980.
> - The live forecast of "Should I spray?" works on the project PC.
> - Still open: answers from the model owner in Landau on two PRZM settings (Henry constant and
>   reference soil moisture); an independent test on new fields; an agronomy check of the 5 mm
>   rain rule and of the dose (environmental-science side).
> - New data arrived from the course on 7 Dec 2026 (a sample table and a chemistry-group data set);
>   examined; used so far to test the broken-run check (204 of 209 labelled runs agree, all 9 broken runs found;
>   [DATA_REPORT section 7](docs/DATA_REPORT.md#7-task-1-checker-tested-on-labelled-runs-8-dec-2026)). It has no new French fields.
> - A code review on 8 Dec 2026 found no leak between training and test data; 7 faults in the farmer
>   tab and 8 smaller faults were fixed (docs/PROJECT_HANDOFF.md, section 15). Still to do on the
>   project PC: run `calendar` again (Part B, extras).
> - New check: how often is the answer of "Should I spray?" wrong, scored against PRZM's own answer on
>   past sprayings (`spraycheck`; docs/PROJECT_HANDOFF.md, section 6.15). Results pending until it is
>   run on the project PC.
> - 14 Dec 2026: settings and rules checked against the public FOCUS documentation (0.1 % limit, rain
>   rule, reference soil moisture, Henry limit, slope); new information-only command `inputcheck` for
>   `.inp` files, and `spraycheck` also scores the FOCUS PAT rain rule as a reference
>   (docs/PROJECT_HANDOFF.md, section 5.3).

## Documents

| Read this | For |
|---|---|
| [docs/DATA_REPORT.md](docs/DATA_REPORT.md) | What the simulation data contains and which part can be trusted |
| [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md) | Models, evaluation, drivers, risk calendar, limits |
| [docs/RELATED_WORK.md](docs/RELATED_WORK.md) | Existing tools and surrogates, baselines |
| [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) | Scope and research questions |
| [docs/NEW_RUNS_PLAN.md](docs/NEW_RUNS_PLAN.md) | Prepared experiment: new simulations with varied spray date, dose and substance |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What is done and what is next |
| [Progress slides](https://claude.ai/artifact/VzutykKbE1M1tja2ZrZHcj) · [first pitch](https://claude.ai/artifact/Y82phRAgCapMtktvPri94c) | Presentations (private until shared by the owner) |

## Main results in detail

- The data: 9,977 real fields in France (a random sample of real pesticide applications), each
  with its own soil, slope and Agri4Cast weather. After the corrected re-run **5,609 fields have a
  full ten-year result** (3,958 as delivered); 1,335 cannot be calculated by PRZM. The weather is
  labelled 1990-1999 but is really 2006-2015.
- With the varied runs the models learn from 16,818 runs (the 5,609 runs sprayed on 1 March plus
  11,209 runs with varied spray dates and doses): 22.6 million rain days (24.6 million before the
  warm-up rule). The pesticide is
  Flufenacet in every run, and the crop is always winter cereals with the same crop calendar.
- In the delivered simulations the pesticide numbers were broken (losses up to 1e34 g/ha) and,
  as the re-runs showed, wrong in all runs. In the corrected runs PRZM's own pesticide balance is
  exact, so all runs are used. The water part did not change.
- Tested by leaving out one year at a time (nine years, 1991-1999, and weather files never used
  in training):

  | | **Varied dates and doses** | Corrected, 1 March only |
  |---|---|---|
  | Runoff, daily R² (curve-number formula alone: 0.940) | **0.986** (0.954-0.993) | 0.986 (0.954-0.993) |
  | Pesticide loss, daily R² (range over years) | **0.965** (0.907-0.976) | 0.948 (0.867-0.986) |
  | Sum of all loss, surrogate / PRZM (range over years) | **0.985** (0.950-1.082) | 0.948 (0.831-1.086) |
  | High-loss days, PR-AUC | **0.973** | 0.965 |
  | Alarms that are real / high-loss days found, limit 0.1 % of the dose (used in the app) | **91.6 % / 91.9 %** | 88.2 % / 91.3 % |
  | Alarms that are real / high-loss days found, old fixed limit of 1 g/ha (kept for comparison) | **92.6 % / 92.6 %** | 91.7 % / 88.0 % |

  "Varied dates and doses" means the models that learned from runs sprayed on many days in spring
  and autumn with three doses (plus the 1 March runs); these are the models the app uses.
  With the varied data, 4,815,867 rain days were scored, 19,654 of them high-loss days at the
  old limit of 1 g/ha (15,798 at 0.1 % of the dose). The old
  weak year 1990 turned out to be the warm-up year: its rows were not a fair test and also
  disturbed training. Without them, daily loss R² rose from 0.917 to 0.965 (varied data). The
  copy is still weakest on the most extreme rain days (80 mm and more).
  There is no untouched final test set: every year 1991-1999 was a test year once, so the scores
  may be slightly optimistic. The saved models are now frozen, so that later tests on new runs
  are honest.
- **Spray date (read straight from PRZM).** Sprayed in autumn (1 Oct - 30 Nov), the mean share of
  the dose lost per season is 0.19 to 0.66 %; sprayed in spring (15 Feb - 30 Apr) it is 0.08 to
  0.10 % (warm-up left out). The chemistry per millimetre of runoff is the same; the difference is how
  much water runs off in the first month. That comes from PRZM's fixed crop calendar: until the
  crop emerges on 12 Nov (the same date in every field and year) much more rain becomes runoff.
  So the sharp step in mid-November is a property of the PRZM scenario, not of nature
  ([docs/MODEL_REPORT.md](docs/MODEL_REPORT.md#what-przm-says-about-the-spray-date-and-why)).
- It is about 60 times faster than PRZM (0.06 s against 3.4 s for ten years of one field; the
  1-March models: 0.01 s).
- Run on 45 years of real weather (1979-2023) for all 5,609 fields with 2.4 kg/ha, sprayed on
  1 March, the surrogate (varied models) shows that the worst year has 2.87 times the loss of the
  median year, and that the five worst years carry 22.7 % of all loss. Mean loss rises from
  1.86 g/ha (1979-2005) to 2.90 g/ha (2016-2023).
- **Sprayed on 15 October instead**, in the same weather, the mean loss is 9.70 g/ha (1979-2005)
  to 12.76 g/ha (2016-2023), about 4 to 6 times more, and the worst years are different years
  (2019, 2014, 2023, 1999, 2000).
- A second surrogate, a small LSTM, beats the trees on daily pesticide loss and on finding
  high-loss days in a first test on two years (1-March data), but is much less exact on small
  losses and puts the total 8 % too low; it still needs the year-by-year test, does not handle
  varied spray dates yet and still uses the warm-up period.

Everything describes the PRZM model for Flufenacet on winter cereals, sprayed between 15 Feb and
30 Apr or between 1 Oct and 30 Nov with 0.24 to 2.4 kg/ha. It is not validated against
measurements.

## History

Earlier state notes, kept as they were written. The numbers in them may be older than the ones
above.

> **Current state, 25 Nov 2026, evening:** all models and tests were run again with a new
> **warm-up rule**. In every run the first crop cycle starts before the simulation, so until
> 12 Nov 1990 PRZM carries an irregular crop. Rain days before that date are now left out, and
> pesticide results of sprayings made before it are not trusted. The year-by-year test therefore
> has nine held-out years (1991-1999) instead of ten. All numbers below were recomputed with this
> rule ([docs/DATA_REPORT.md, section 6](docs/DATA_REPORT.md#the-warm-up-period-25-nov-2026-evening)).
> A new five-tab app was written, and a second 45-year run with spraying on 15 October was added.
>
> **25 Nov 2026:** the models are now trained on simulations with **varied spray
> dates and doses**. Every field with a corrected result got two more PRZM runs, one sprayed in
> spring (15 Feb - 30 Apr) and one in autumn (1 Oct - 30 Nov), with 0.24, 1.20 or 2.40 kg/ha. The
> earlier models, trained on the corrected runs that are all sprayed on 1 March with 2.4 kg/ha,
> are kept for comparison. Details: [docs/MODEL_REPORT.md, section 4](docs/MODEL_REPORT.md#4-results-with-varied-spray-dates-and-doses).
>
> **23 Nov 2026:** two settings in the delivered simulations were wrong (the Henry constant and
> the reference soil moisture), which made the pesticide numbers wrong in every run; all fields
> were re-run with [`rerun`](#step-2-redo-the-simulations-with-corrected-settings-windows-only)
> ([docs/DATA_REPORT.md, section 6](docs/DATA_REPORT.md#6-local-re-runs-two-settings-are-wrong-23-nov-2026)).
> The old results are kept in `docs/results/delivered/` and `docs/figures/delivered/`; an
> old-vs-new table is at the top of [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md).

## How to run it, step by step

There are three ways to use this repository:

- **Part A: try it in 5 minutes.** No data needed. The trained models are already in the repository.
- **Part B: redo the whole project from the raw simulation data**, with the corrected simulations.
  Roughly 2-3 hours, most of it waiting for PRZM on a Windows PC.
- **Part C: the delivered data.** The same steps on the simulations as delivered, which is how the
  fault was found.

You need Python 3.10 or newer and Git. All commands are typed in a terminal
(on Windows: "PowerShell" or "Command Prompt").

### Part A: try it in 5 minutes

**Step 1. Download the repository.**

```bash
git clone https://github.com/saadnajib/RunoffWatch.git
```
```bash
cd RunoffWatch
```

**Step 2. Make a private Python environment** (keeps this project's packages apart from your others).

```bash
python -m venv .venv
```

Switch it on. On Windows:

```bash
.venv\Scripts\activate
```

On Mac or Linux:

```bash
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Do this "switch on" step again each time you open a new terminal.

**Step 3. Install the project.** Takes 1-2 minutes.

```bash
pip install -e ".[dev,app]"
```

**Step 4. Check that it works.** This runs the automatic tests (about a minute).

```bash
python -m pytest -q
```

Without PyTorch you should see `672 passed, 1 skipped`: the whole LSTM test file is skipped. That
is fine. With PyTorch installed the LSTM file adds 12 tests, so `684 passed` (counted, not run on
8 Dec 2026).

**Step 5. Ask the model a question.** This compares 7 possible spray days for a made-up weather example.

```bash
python -m runoffwatch whatif
```

You get a table with one row per spray day and the predicted pesticide loss
on the spray day and the 14 days after it (15 days in all; `--horizon` changes the 14). Lower is
better. It uses the same models as the app (`models/varied/` when that folder is there, otherwise
`models/`); the first line of the output names the folder.

**Step 6. Open the app.** It needs Python 3.10 or newer. From the repository root:

```bash
pip install -e ".[app]"
```
```bash
streamlit run app.py
```

(If you did step 3, the first command is already done.) Your browser opens the app. It has
seven tabs. Each tab answers one question, starts with the answer and names the project task it
belongs to; details are in fold-out boxes.

| Tab | What it does |
|---|---|
| Should I spray? | Task 4, the farmer view: type a town and say how water behaves on the field after rain; the tab gets the rain of the last days and the forecast itself, checks nine spray days and says "spray today" or "wait" (needs the internet). For each spray day it adds up the loss on the spray day and the days after it (setting "Days after the spray day to add up", start value 7, so 8 days). A spray day with 5 mm of rain or more is always "Avoid", whatever the predicted loss. It does not ask for the slope: in PRZM the amount of runoff water comes from the curve number and does not depend on slope (slope only changes soil erosion), and the models give the slope about zero weight |
| Pick a spray day | Task 4, the advisor: which spray day loses the least pesticide? Set weather, field and spraying in three steps; a green box names the best and the worst day. The loss is added up over the spray day and the days after it (start value 14, so 15 days) |
| Risk calendar | Task 2: how much rain after spraying is dangerous? PRZM's own results: the chance that a rain day is a high-loss day, by rain on the day and time since spraying, and by month, for spring or autumn spraying |
| Is the copy right? | Tasks 3 and 2: does the copy get the amounts right, does it warn on the right days, and how fast is it. The test years are named both ways, for example "simulated year 1991 (weather of 2007)": the runs label their years 1990-1999, but their weather is the real weather of 2006-2015 |
| Spring or autumn? | Task 2: PRZM's own results; spraying in autumn loses about 5 times more on average (2 to 8 times, depending on the half-month) of the dose than in spring, and why |
| 45 years of weather | Task 3 put to use: the copy on 1979-2023 weather for all fields, spraying on 1 March or 15 October, side by side. Years here are real calendar years, so the training years are 2006-2015 |
| About | What this is, how to use each tab, the four tasks, what a high-loss day is, the limits and which models are loaded |

In the app a high-loss day is a day on which the field loses at least a chosen share of the dose
(start value 0.1 %, adjustable from 0.01 to 0.5 %). The 0.1 % is our own starting value, not an
official limit.

The dose box in the tabs "Should I spray?" and "Pick a spray day" only takes doses inside the
trained range (0.24 to 2.4 kg/ha). A dose between the trained ones was checked at 0.6 kg/ha.

The first tab, "Should I spray?", needs the internet: it sends the place name you type and the
coordinates rounded to two decimals (about 1 km) to the public weather service Open-Meteo, and
nothing else. All other tabs work offline. Outside the spray season (for example in winter after
about 10 December) the first tab gives no answer; open "Settings" there and choose an earlier first
day to look back. The live forecast was tried on the project PC on 30 Nov 2026 and works (see
[docs/PROJECT_HANDOFF.md, section 7.1](docs/PROJECT_HANDOFF.md#71-the-app-rewritten-25-nov-redesigned-26-nov-risk-calendar-and-farmer-view-added-29-nov-2026)).
It has not been tried on other machines or on a phone.

Apart from the weather of the first tab, the app reads only the models and result tables that are
in the repository. No simulation data is needed. Stop it with `Ctrl+C` in the terminal.

On Windows: if the app stopped at start with many lines "Model format error, expect a tree here",
your copy has the model files with Windows line ends. This is fixed since 26 Nov 2026; run
`git pull` and start the app again.

**Optional: use your own weather.** Make a CSV file with the columns
`date, rain_mm, temp_c` (and `pan_evap_mm` if you have it), one row per day,
starting about 30 days before the first spray day. Then:

```bash
python -m runoffwatch whatif --weather my_weather.csv --first-day 2027-03-01 --candidates 7
```

Add `--dose 1.2` to give the dose in kg/ha (default 2.4); the app has a dose field too. As in the
app, a dose outside the doses the models were trained on is refused. A wrong value (a date that is
not YYYY-MM-DD, `--candidates 0`, a missing file, a weather file without `temp_c`) ends with one
line that says what is wrong, not with a long error listing.

### Part B: from the raw data to the corrected results

Do Part A, steps 1-3, first.

The commands below work on the **corrected** simulations unless you say otherwise. They read
`data/raw/runs_fixed/` and write to `data/interim_fixed/`, `data/processed/features_fixed.parquet`,
`models/`, `docs/results/` and `docs/figures/`. A path you give yourself (for example `--runs`)
always wins.

**Step 1. Get the data.** Download the ten `.7z` files (`run_000000_to_000999__....7z`
to `run_009000_to_009976__....7z`, 350 MB in total) from the project's Google Drive
folder and put them into the folder `data/raw/archives/` (create it if it does not
exist). Do not rename or unpack them. The data is never uploaded to GitHub. Then unpack them:

```bash
python -m runoffwatch extract
```

You get 9,977 run folders in `data/raw/runs/` (about 3.7 GB). These are the delivered simulations.

#### Step 2. Redo the simulations with corrected settings (Windows only)

PRZM itself is a Windows program (`WINPRZM.exe`, in this year's project cloud folder). It needs
about 3 seconds per field, so all 6,958 fields with input files take roughly 1.5 hours with four
runs at a time.

1. Put the program at a short path without spaces, for example
   `C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe`. PRZM cannot handle long paths.
2. Make sure the original runs are unpacked in `data/raw/runs/` (step 1).
3. Try 20 fields first:

```bash
python -m runoffwatch rerun --exe C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe --limit 20
```

4. If that works, run all of them. The command skips fields that are already done, so you can stop
   it with Ctrl+C and start it again later:

```bash
python -m runoffwatch rerun --exe C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe
```

The new results go to `data/raw/runs_fixed/` in the same layout as the originals, with a log in
`rerun_log.csv`. In the log, `ok` means the field finished. `przm_error` means PRZM itself could
not calculate the field: it shows an error box titled "Fortran", and the command then stops that
run and goes on, so nobody has to click. These fields are skipped on the next start; add
`--retry-failed` to try them again. Most of them are fields that gave no results in the delivered
data either. By default the Henry constant becomes `0.37E-06` and the reference soil moisture
`1`; `--henry keep` or `--moisture-ref keep` leaves one of them as delivered.

**Optional: runs with other spray dates and doses.** In all delivered runs every field is sprayed
on 1 March with 2.4 kg/ha, so the models cannot say anything about another spray day or another
dose. `rerun --variants N` makes N extra copies of every field, each with a varied spray date and
dose. By default each copy gets one of two spray windows (15 Feb to 30 Apr, or 1 Oct to 30 Nov),
one of three doses (0.24, 1.20 or 2.40 kg/ha) and, inside its window, a different random spray day
in each of the ten simulated years. With two copies, a field gets one spring and one autumn copy.

A trial with 10 fields (20 runs) worked with the real PRZM program, and on 25 Nov 2026 the full
set (11,218 runs) was made and analysed (docs/MODEL_REPORT.md, section 4). Try 10 fields first:

```bash
python -m runoffwatch rerun --exe C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe --variants 2 --limit 10
```

If that works, run all of them:

```bash
python -m runoffwatch rerun --exe C:\Temp\X3MZI0OQ2D67EUQHFZ\WINPRZM.exe --variants 2
```

The results go to `data/raw/runs_varied/`, in folders named `<field>__v1`, `<field>__v2`. The
spray plan of every copy (window, dose, spray dates) is written to `rerun_plan.csv` in the same
folder. Only fields that already have a finished result in `data/raw/runs_fixed/` are used
(5,609 fields), so two copies are 11,218 runs: about 2.6 hours at 3.4 seconds per run with four at
a time, and about 6.5 GB of results (the weather file is not copied again). The plan depends only
on the seed, the field name and the copy number, so the same command always makes the same runs,
and it can be stopped and started again. Other choices: `--spray-windows 15.02-30.04,01.10-30.11`,
`--doses 0.24,1.20,2.40`, `--seed 1`.

**Analysing the runs with varied spray dates and doses.** The analysis side can now handle these
runs. The models get two more inputs: the day of the year of the last spraying and its dose. Do
step 3 below for the corrected data first, because this data set also uses its results. Then run
these commands in this order.

The result folders made by `rerun --variants` come without the weather file. This command puts
each field's weather file into them. It must run before `inventory`:

```bash
python -m runoffwatch add-weather
```

Then the usual steps, with `--dataset varied`:

```bash
python -m runoffwatch --dataset varied inventory
```
```bash
python -m runoffwatch --dataset varied qc
```
```bash
python -m runoffwatch --dataset varied audit
```
```bash
python -m runoffwatch --dataset varied features
```
```bash
python -m runoffwatch --dataset varied train --models models/varied_mine
```
```bash
python -m runoffwatch --dataset varied train --cv
```

The shipped `models/varied/` is frozen, so `train` needs a folder of its own (`--models`);
`train --cv` writes no models and needs no `--models`.

Optional, the 45-year run with the new models:

```bash
python -m runoffwatch --dataset varied france
```

And a second 45-year run with spraying on 15 October, kept apart from the first:

```bash
python -m runoffwatch --dataset varied france --spray 15.10 --scenario autumn
```

`--scenario autumn` writes the results to `docs/results/varied/autumn/` and the figures to
`docs/figures/varied/autumn/`, so the 1 March run is not overwritten. The app shows both.

Run `train`, `train --cv` and `france` as **separate commands**, one after the other, not in one
go: this data set is large, and each step needs about 12 GB of memory. `train` takes about
22 minutes, `train --cv` about 70 minutes (measured on the project PC).

The feature table holds the corrected runs (sprayed on 1 March) plus the copies with varied spray
dates and doses. Models go to `models/varied/`, results to `docs/results/varied/` and figures to
`docs/figures/varied/`, so nothing of the corrected data set is overwritten. `train` also writes
`loss_by_spray_date.csv` and the figure `m9_loss_by_spray_date.png`: the share of the dose lost in
the year after spraying, by half-month of spraying, straight from PRZM. `train --cv` adds scores
per spray window and per dose. The LSTM comparison is not adapted: it refuses runs that are not
sprayed on 1 March. The app (`streamlit run app.py`) uses the models in `models/varied/`
when that folder is there, and otherwise the 1-March models in `models/`. Since 8 Dec 2026
`python -m runoffwatch whatif` does the same; with `--dataset` or `--models` it uses the models
named there (for example `--dataset corrected whatif` uses the 1-March models in `models/`).

Unconfirmed: the delivered dose of 2.4 kg/ha looks about ten times higher than usual field rates
of flufenacet products (a few hundred grams per hectare). This comes from general knowledge and
has not been checked against a product label or with the model owners. It is the reason
0.24 kg/ha is among the default doses.

The next steps also work on Mac or Linux: copy the folder `data/raw/runs_fixed/` there.

**Step 3. Run the six commands below, one after the other, in this order.**
Each one needs the results of the one before.

| # | Command | What it does | What you get |
|---|---|---|---|
| 1 | `inventory` | Finds what is different between the runs | `data/interim_fixed/inventory_*.csv` |
| 2 | `qc` | Reads every run and does basic checks | `data/interim_fixed/runs_qc.csv` and one daily table per run |
| 3 | `audit` | **Task 1:** decides which results can be trusted (here: PRZM's own balance error must stay small) | `data/interim_fixed/run_quality.csv`, `docs/results/quality_summary.json`, figures `docs/figures/q*.png` |
| 4 | `features` | Builds the table the models learn from (one row per rain day) | `data/processed/features_fixed.parquet` |
| 5 | `train` | **Tasks 2 and 3:** trains the emulator and the high-loss classifier | `models/`, figures `docs/figures/m*.png`, `docs/results/model_metrics.json` |
| 6 | `train --cv` | Honest test: leaves out one year at a time (the slow one) | `docs/results/cv_summary.json`, `cv_by_year.csv` |

```bash
python -m runoffwatch inventory
```
```bash
python -m runoffwatch qc
```
```bash
python -m runoffwatch audit
```
```bash
python -m runoffwatch features
```
```bash
python -m runoffwatch train --models models/mine
```
```bash
python -m runoffwatch train --cv
```

The models that came with the repository are frozen (see the note under the extras), so `train`
without `--models` stops with "The models in models are frozen". With `--models models/mine` your
own models go to a folder of their own. Only `train`, `whatif` and `check` take `--models` (see
`python -m runoffwatch <command> --help`); for example
`python -m runoffwatch whatif --models models/mine`. The app has no model option: it always uses
`models/varied/` when that folder is there, and otherwise `models/`. `france` and `calendar` take
no `--models` either; they follow `--dataset`.

On the delivered data these six steps took about 30 minutes on a laptop with 4 cores, most of it
`train --cv`. The corrected data has more fields with results, so expect somewhat longer. One data
set needs about 5 GB of free disk space (measured on the delivered data); both need about twice that.

**Optional extras** (need the steps above; times are approximate, measured on the delivered data):

| Command | What it does | Time |
|---|---|---|
| `pip install -e ".[lstm]"` then `python -m runoffwatch lstm` | Trains a second surrogate, an LSTM neural network, and compares it with the tree surrogate on the same test data | about 10-20 min |
| `python -m runoffwatch france` | Runs the surrogate on the 1979-2024 Agri4Cast weather for France (needs `france_weather_1979_2024.csv` in `data/raw/france_weather/`; pass it with `--weather`). `--spray DD.MM` and `--dose` set the spray day and dose of every year (default 01.03 and 2.4 kg/ha). Add `--scenario NAME` to keep a second spraying apart, for example `france --spray 15.10 --scenario autumn` (results go to `docs/results/autumn/`) | about 8 min |
| `python -m runoffwatch design` | Writes run files for NEW simulations (varied spray date, dose, substance) into `data/design/`. Nothing is uploaded; see [docs/NEW_RUNS_PLAN.md](docs/NEW_RUNS_PLAN.md) | about 1 min |
| `python -m runoffwatch --dataset dosecheck check` | Scores the frozen models on runs they were not trained on; trains nothing. Results go to `docs/results/varied/dose_check/` | not measured yet |
| `python -m runoffwatch --dataset varied spraycheck`, then `python -m runoffwatch --dataset dosecheck spraycheck` | How often is the answer of "Should I spray?" wrong? Scores the app's OK / Caution / Avoid against PRZM's own answer on past sprayings, and against rules that look at rain only; trains nothing. Needs `train --cv` (and `check` for the dose check) first. Writes `spray_verdict_check.json` and `.csv` to the results folder (docs/PROJECT_HANDOFF.md, section 6.15) | under 1 min on test data; allow a few minutes |
| `python -m runoffwatch --dataset varied hurdle` (first a trial: add `--years 1993 1998 --sample 0.2`) | A test only: the current runoff water model against a hurdle (two-part) model, both trained again in every fold of `train --cv`; prints "hurdle better" or "no clear gain" (result 11 Dec 2026: no clear gain, daily R² 0.981 vs 0.986). Saves no model; writes `hurdle_check.json` and `hurdle_check_by_year.csv` to `docs/results/varied/` (docs/PROJECT_HANDOFF.md, section 6.16). Refused for `dosecheck` | about 1 hour on the project PC, about 6 GB; the trial a few minutes |
| `python -m runoffwatch --dataset varied calendar` | Writes the two risk-calendar tables (limit as a share of the dose) from the feature table; trains nothing. Without `--dataset` for the 1-March-only runs. Since 8 Dec 2026 the last row is "after 16 weeks" and also counts rain days more than a year after spraying; the stored tables leave those days out until both commands are run again on the project PC | under 1 min |

The data set `dosecheck` is a test only: 500 extra runs with 0.6 kg/ha, a dose the models have not
seen, made with `--dataset dosecheck rerun` (steps in docs/PROJECT_HANDOFF.md, section 8.3).
Result of 27 Nov 2026: runoff R² 0.988 and pesticide loss R² 0.980, as good as at the trained doses.
This tests the dose only, because the fields and their weather were in the training data.
The saved models are frozen: `models/FROZEN.json` holds a fingerprint of every model file, and
`train` refuses to overwrite a frozen folder (`train --cv` still works). Since 8 Dec 2026 the check
looks at every model file in the folder: a file without a fingerprint in `FROZEN.json` counts as
changed, so an empty or partial entry no longer passes.

**Step 4. Look at the results.**

| The four project tasks | Where to look |
|---|---|
| **Task 1.** Find the broken simulations | [docs/DATA_REPORT.md](docs/DATA_REPORT.md), numbers in `docs/results/quality_summary.json` |
| **Task 2.** Predict high-loss days and explain them | [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md), sections 3 to 5 |
| **Task 3.** Fast copy of the simulator (emulator) | [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md), sections 1 to 4; try it with Part A, steps 5 and 6 |
| **Task 4.** Spray-day advisor | [docs/MODEL_REPORT.md, section 6](docs/MODEL_REPORT.md#6-spray-day-advisor-prototype); in the app, the tabs "Should I spray?" and "Pick a spray day" |

Running Part B overwrites the figures and result files that came with the repository
(`docs/results/`, `docs/figures/`). The reports were written with exactly those files, so small
differences after your own run are normal. The shipped models in `models/` are frozen and are not
overwritten.

### Part C: the delivered data (how the fault was found)

The same steps work on the simulations as delivered. Put `--dataset delivered` right after
`python -m runoffwatch`, before the command. Do Part B, step 1 first (`extract` always unpacks the
delivered data; no re-run is needed).

```bash
python -m runoffwatch --dataset delivered inventory
```
```bash
python -m runoffwatch --dataset delivered qc
```
```bash
python -m runoffwatch --dataset delivered audit
```
```bash
python -m runoffwatch --dataset delivered features
```
```bash
python -m runoffwatch --dataset delivered train --models models/delivered_mine
```
```bash
python -m runoffwatch --dataset delivered train --cv
```

These read `data/raw/runs/` and use `data/interim/` and `data/processed/features.parquet` on the
way. `audit` uses the plausibility rule (the "envelope") that found the broken runs. The results
live in `docs/results/delivered/`, `docs/figures/delivered/` and `models/delivered/`, so they never
overwrite the corrected ones. The extras take the same option, for example
`python -m runoffwatch --dataset delivered whatif` uses the models in `models/delivered/`.

### If something goes wrong

| Message | What to do |
|---|---|
| `No module named runoffwatch` | The environment is not switched on (Part A, step 2), or step 3 was skipped |
| `No .7z or .zip archives in data/raw/archives` | The data files are not in that folder (Part B, step 1) |
| `No run folders ... under data/raw/runs_fixed` | Run `rerun` first (Part B, step 2), or add `--dataset delivered` to work on the delivered data |
| `No run folders ... under data/raw/runs` | Run `extract` first |
| `... runs_qc.csv` or `run_quality.csv` not found | A step was skipped, or you mixed data sets; run the commands of Part B, step 3 in order, all with or all without `--dataset delivered` |
| `missing [...]. Run python -m runoffwatch train first` | The `models/` folder is empty; run `git checkout models` to get the shipped models back |
| `The models in ... are frozen` | `train` does not overwrite the shipped models; add `--models models/mine` to train your own (Part B, step 3) |
| `python` is not recognised (Windows) | Use `py` instead of `python` |

Other useful commands: `python -m runoffwatch --help` lists everything;
`python -m runoffwatch run data/raw/runs/<archive>/<run folder>` makes a
report for one single run.

## What is here

| Path | Purpose |
|---|---|
| `runoffwatch/przm_io.py`, `przm_inp.py` | Read PRZM run folders: daily results in plain units, field and soil settings |
| `runoffwatch/batch.py` | Unpack archives, inventory what differs between runs, quality-check every run |
| `runoffwatch/rerun.py` | Runs PRZM again on Windows with the two corrected settings |
| `runoffwatch/quality.py` | Task 1: which results can be trusted (envelope rule, Isolation Forest, causes) |
| `runoffwatch/features.py` | One row per rain day: weather, spray history and soil inputs |
| `runoffwatch/models.py` | Surrogate (runoff x concentration), high-loss classifier, baselines, evaluation |
| `runoffwatch/whatif.py`, `app.py` | Spray-day advisor (library and command line; high-loss limit as a share of the dose) and the seven-tab Streamlit app |
| `runoffwatch/weather.py` | Place search and weather (last days and forecast) from Open-Meteo for the tab "Should I spray?"; standard library only |
| `runoffwatch/figures.py`, `report.py` | Figures and single-run report |
| `models/` | Trained models (LightGBM text files, about 16 MB with the sub-folders `varied/` and `delivered/`) |
| `docs/figures/`, `docs/results/` | Figures and result tables used in the reports |
| `runoffwatch/lstm.py` | Second surrogate: an LSTM, compared with the trees |
| `runoffwatch/longrun.py` | Surrogate on 45 years of Agri4Cast weather for France |
| `runoffwatch/design.py` | Generator for new simulation runs (run files and task archives) |
| `tests/` | 684 tests on synthetic run folders (no project data in git; 672 run without PyTorch) |
| `tests/test_weather.py` | Tests of the weather module; they never use the network (made-up answers) |
| `runoffwatch/pipeline.py`, `plots.py`, `przm_spikes.py`, `examples/` | Earlier exploration code, kept for reference |

Code and documents were written with the help of an AI assistant (Claude).
