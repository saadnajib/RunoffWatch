# RunoffWatch – Roadmap

Updated after the project presentation (4 Nov 2026), the first full run on
the real data (12 Nov 2026), the second round of work (16 Nov 2026) and the corrected re-run with
retrained models (23 Nov 2026), the rerun of all models and tests with the warm-up rule
(25 Nov 2026, evening), the frozen models and the dose check (26-27 Nov 2026), the risk calendar
and farmer tabs (29-30 Nov 2026), and the state and code review on 8 Dec 2026. Results so far: [DATA_REPORT.md](DATA_REPORT.md),
[MODEL_REPORT.md](MODEL_REPORT.md).

**What the supervisor asked for, and where it stands**

| Feedback from the presentation | Status |
|---|---|
| The surrogate model is what makes this project different; make it the core | First version trained and evaluated (Phase 4) |
| Frame it as a decision tool for farmers ("spray today or wait?") | Seven-tab app; the first tab "Should I spray?" gets the forecast itself and says "spray today" or "wait". Spray dates and doses can be compared since the varied runs (25 Nov 2026); other products cannot yet (Phases 5 and 6) |
| Look into the extreme days and the odd decay numbers; ask Landau | Done: two input settings were wrong (Henry constant, reference soil moisture); all fields re-run with corrected settings and all models retrained, see DATA_REPORT.md section 6. Confirmation from the model owners is pending |
| Check related work, find baselines to beat | First review in [RELATED_WORK.md](RELATED_WORK.md); two baselines implemented |
| Visualise the data | 17 figures in `docs/figures/` (54 with the sub-folders `delivered/` and `varied/`) |

## Phase 0 – Repository setup ✅
Reader, tests, CI, data layout.

## Phase 1 – Get to know the data ✅
`extract`, `inventory`, `qc`. Answered: 3,958 usable runs (not 10,000); weather
and soil vary; pesticide, dose and spray date do not.

## Phase 2 – Task 1: which results can be trusted ✅ (first version)
`python -m runoffwatch audit`. Envelope rule per run and year, Isolation Forest
as a second opinion, analysis of which settings cause the breakdown.

Still to do:
- [ ] Send the questions in DATA_REPORT.md §5 to the Landau group (Sarah)
- [ ] Sarah reviews about 20 flagged and 20 unflagged runs by eye
- [x] Simulations re-run locally with corrected settings (23 Nov 2026) and everything redone on them
- [x] Warm-up period investigated (25 Nov 2026): the first crop cycle starts before the simulation,
      so rain days before 12 Nov 1990 are left out; all models and tests rerun (DATA_REPORT.md section 6)
- [ ] Ask the model owner in Landau whether the crop cycle starting before the simulation is
      intended, and whether a warm-up year is normally discarded

## Phase 3 – Feature table ✅
`python -m runoffwatch features`. One row per rain day, 33 inputs, all from
weather, spray history and soil; nothing from PRZM output.

## Phase 4 – Tasks 2 + 3: surrogate and high-loss detection ✅ (first version)
`python -m runoffwatch train`. Two-stage surrogate (runoff x concentration),
high-loss classifier, baselines, SHAP ranking, risk calendar. Tested by leaving
out one year at a time, on weather files never used in training.

Still to do:
- [x] Leave-one-year-out evaluation (`train --cv`): scores now come with a range over nine years, 1991-1999 (1990 is the warm-up year)
- [x] Final models trained on all years
- [x] Underestimation of large losses reduced (concentration model now trained on amounts, not logarithms); not removed
- [x] Sequence model (LSTM) as a second surrogate, compared on the same test rows (`python -m runoffwatch lstm`)
- [ ] Year-by-year test for the LSTM (about 2 hours); if its lead holds, make it the main surrogate
- [ ] Adapt the LSTM to varied spray dates and to the warm-up rule (it still uses the warm-up period)
- [ ] Look at the days where the surrogate is most wrong; are they special (snow, very long dry spells)?
- [ ] SHAP for the surrogate itself, not only for the classifier
- [ ] Run the hurdle test for the runoff water on the project PC (`python -m runoffwatch --dataset varied hurdle`, first with `--years 1993 1998 --sample 0.2`) and write down the verdict; the frozen models stay as they are either way (PROJECT_HANDOFF.md 6.16)
- [ ] Sarah: do the driver ranking and the risk calendar make physical sense?

## Phase 5 – Farmer tool ✅ (prototype)
`streamlit run app.py` or `python -m runoffwatch whatif`. Compares candidate
spray days for a weather table and a soil.
- [x] New app (25 Nov 2026), redesigned on 26 Nov; now seven tabs: "Should I spray?", "Pick a spray
      day", "Risk calendar", "Is the copy right?", "Spring or autumn?", "45 years of weather", "About"
- [x] High-loss limit as a share of the dose (26 Nov 2026; start value 0.1 %, adjustable)
- [x] Risk calendar tab with the limit as a share of the dose (29 Nov 2026; command `calendar`)
- [x] Farmer tab "Should I spray?" (29 Nov 2026): gets the rain of the last days and the forecast
      itself (`runoffwatch/weather.py`, Open-Meteo), checks nine spray days and gives one answer
- [x] Real forecast weather fed in: the live forecast works on the project PC (tried 30 Nov 2026);
      not yet tried on other machines or on a phone
- [x] Code review (8 Dec 2026): the app builds the same features as training, no leak between
      training and test data; 7 faults in the farmer tab fixed (no slope question, old forecasts,
      reasons for "Wait", season hint, new warnings, places with the same name) and 8 smaller faults
      (year labels, command-line errors, `whatif` uses the app's models, one test for a high-loss
      day, risk calendar counts days more than a year after spraying, stronger frozen-model check,
      wording of tiny losses and of the spring/autumn ratio)
- [ ] Run `python -m runoffwatch --dataset varied calendar` and `python -m runoffwatch calendar`
      again on the project PC, so that the stored risk tables also count rain days more than a
      year after spraying

Still to do:
- [ ] Show uncertainty (for example a range from several forecast members)
- [ ] Agronomy check of the 5 mm rain rule (a spray day with 5 mm of rain or more is "Avoid") and
      of the dose (environmental-science side)

## Phase 6 – New simulation runs (prepared; now possible locally)
**25 Nov 2026:** runs with varied spray date and dose were made locally (`rerun --variants 2`,
11,209 usable runs) and the models retrained with spray day and dose as inputs; see MODEL_REPORT.md,
section 4. Half-life (DT50) and sorption (Koc) are still not varied.
`python -m runoffwatch design` writes the run files; see [NEW_RUNS_PLAN.md](NEW_RUNS_PLAN.md).
- [x] Generator for a designed experiment: spray date, dose, half-life and sorption varied; control
      group that changes only the Henry constant
- [x] Models frozen on 26 Nov 2026 (`models/FROZEN.json`), so that later tests on new runs are honest
- [x] Dose check (27 Nov 2026): 500 runs with 0.6 kg/ha, a dose the models never saw; loss R² 0.980
      (`docs/results/varied/dose_check/new_runs_check.json`). Tests the dose only: fields and weather were known
- [ ] Independent test on new fields that played no part in training
- [ ] Agreement of the model owners; the spray date must be read from the run file on their side
- [ ] Submit, read the results with the existing pipeline, add dose / DT50 / Koc as model inputs
- [ ] Then the advisor can compare days, doses and substances

## Phase 6b – More weather (Agri4Cast) ✅
`python -m runoffwatch france`.
- [x] The 695 weather files are Agri4Cast grid cells; the runs' "1990-1999" is really 2006-2015
- [x] Surrogate run on the 1979-2024 Agri4Cast weather for France: 5,609 fields x 45 years (corrected data)
- [x] Second 45-year run with spraying on 15 October (`france --spray 15.10 --scenario autumn`, 25 Nov 2026)
- [ ] Check a sample of those predictions against PRZM itself (`WINPRZM.exe` is available)

## Phase 6c – Things the project cloud folder made possible
- [x] Try `WINPRZM.exe` on a Windows computer with the example run
- [x] Test the Henry constant locally (30 test runs, DATA_REPORT.md section 6)
- [ ] Use the real substances and doses of the sampled fields (available per field, with properties
      for 17 substances) for a realistic scenario

## Phase 7 – Report and presentation
- [ ] Report (Sarah: environmental part; Saad: methods)
- [x] Progress slides (16 Nov 2026): https://claude.ai/artifact/VzutykKbE1M1tja2ZrZHcj
- [ ] Final slides
- [ ] Verify the entries marked "[not verified]" in RELATED_WORK.md before citing them

## Open questions
- [ ] Answers from Landau ([DATA_REPORT.md §5](DATA_REPORT.md#5-questions-for-the-landau-group)),
      above all from the model owner on the two PRZM settings we changed (Henry constant and
      reference soil moisture)
- [ ] New data arrived from the course on 7 Dec 2026 (a sample table and a chemistry-group data set);
      examined; broken-run check tested on it (DATA_REPORT section 7). Open: extend the copy to many substances?
- [x] Is "1 g/ha in one day" a sensible definition of a high-loss day? Answered: no, a fixed g/ha
      limit cannot hold across compounds whose doses differ by a factor of 100 or more
- [x] Limit for a high-loss day as a share of the dose, adjustable (26 Nov 2026: in the app, start
      value 0.1 %, and in the alarm scores; MODEL_REPORT.md, section 4). Still open: which share is
      serious for which compound group (environmental-science side)
- [ ] Course deadline
- [ ] New team member on the Kaiserslautern side?
