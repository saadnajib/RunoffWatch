# RunoffWatch – Project Scope

**Course:** ETX8 Landscape-modelling project, RPTU Kaiserslautern-Landau, winter 2026/27
**Team:** Saad Najib (Computer Science) · Sarah [surname] (Environmental Science)
**Slides:** https://claude.ai/artifact/Y82phRAgCapMtktvPri94c
**Version:** 4 (8 Dec 2026), after the project presentation on 4 Nov 2026, the corrected re-run and the runs with other spray dates and doses

## One-sentence summary

We build a fast machine-learning surrogate of the PRZM pesticide model that
predicts, from daily weather and soil, how much pesticide is washed off a field
after spraying, and we use it for a spray-day advisor prototype.

## What changed after the presentation

| Feedback | Decision |
|---|---|
| The idea looks like the other two groups'. What is different? | The **surrogate model** is now the core of the project, not a bonus. The Landau side asked for one, and no published ML surrogate of PRZM was found (RELATED_WORK.md). |
| Make it useful for a farmer: "spray today or tomorrow?" | A what-if tool on top of the surrogate (prototype exists). |
| Could it also compare pesticide A with B, or doses? | **Doses and spray dates: yes.** The runs with other spray dates and doses were made on the project PC on 25 Nov 2026, and the models are trained on them. **Other pesticides: no.** Every run still uses Flufenacet; that needs new PRZM runs. |
| The extreme days and decay numbers: bug or real? | Checked on all runs, then with local test runs: two input settings were wrong (Henry constant, reference soil moisture); all fields were re-run with corrected settings (DATA_REPORT.md, section 6). Data quality control became Task 1. |
| Check related work and baselines | RELATED_WORK.md; two baselines are implemented and compared. |

## Research questions

1. **Trust:** which simulation results are physically plausible, and can that be decided automatically?
2. **Surrogate:** how well can a machine-learning model reproduce PRZM's daily runoff and pesticide loss
   for weather and years it has never seen, and how much faster is it?
3. **Drivers:** which weather and soil conditions turn a rain day into a high-loss day, and when in the
   year is the risk highest?
4. **Use:** can the surrogate support a simple decision, such as choosing the spray day within a weather forecast?

## Data

About 10,000 run folders of the FOCUS PRZM model from the project cloud, of
which 3,958 contain results as delivered; after a local re-run with corrected
settings 5,609 have a full ten-year result. Each run is a real field in France (a random sample
of real pesticide applications) with its own soil, slope and Agri4Cast weather:
10 years of daily weather (labelled 1990-1999, really 2006-2015), field and
soil settings, and daily runoff and pesticide loss. 695 different weather
files as delivered (740 after the re-run); slope and soil vary; pesticide (Flufenacet) and crop
(winter cereals) are the same in every run. As delivered, every run is sprayed on 1 March with
2.4 kg/ha. Since 25 Nov 2026 every field with a corrected result also has one copy sprayed in spring
(15 Feb - 30 Apr) and one in autumn (1 Oct - 30 Nov), with 0.24, 1.20 or 2.40 kg/ha.
Details and quality problems: [DATA_REPORT.md](DATA_REPORT.md).

## Tasks

### Task 1 – Data quality audit (done, first version)
Physical plausibility rule per run and year ("envelope rule"), Isolation
Forest as a machine-learning second opinion, and an analysis of which run
settings cause the breakdown. Output: a trusted subset and a list of
questions for the model owners.

### Task 2 – High-loss days and their drivers (first version done)
Classifier for days with at least 1 g/ha pesticide loss; comparison with a
rain rule, logistic regression and the surrogate; SHAP ranking of the drivers;
risk calendar by month and by rain amount x time since spraying. Since 26 Nov 2026
the app and the alarm scores count a high-loss day as a day that loses at least a
chosen share of the dose (start value 0.1 %); the classifier still uses 1 g/ha.

### Task 3 – Surrogate of PRZM (core; first version done)
Two stages that follow the physics:

    runoff model          weather + soil                 -> mm of water running off
    concentration model   history since spraying + soil  -> g/ha of pesticide per mm runoff
    pesticide loss = runoff x concentration

Physics-informed: the textbook curve-number runoff is an input, so the model
only learns PRZM's soil-moisture correction. Compared against the curve-number
formula alone and a simple decay formula. Tested by leaving out one year at a
time, on weather files never used in training.

### Task 4 – Spray-day advisor (prototype done)
Streamlit app and command line: for a weather table and a soil, compare the
predicted loss for several candidate spray days.

### Task 5 – Extensions
- **Second surrogate (LSTM), done:** a sequence model that reads the daily weather directly,
  compared with the tree surrogate on the same test data (MODEL_REPORT.md).
- **New PRZM runs, partly done:** runs with other spray dates and doses were made on the project
  PC on 25 Nov 2026 (11,209 usable runs). Still only prepared: varied substance properties and a
  control group for the Henry constant ([NEW_RUNS_PLAN.md](NEW_RUNS_PLAN.md)).
- **More weather, done:** the surrogate was run on the 1979-2023 Agri4Cast weather for France
  (MODEL_REPORT.md).

## Team roles

| Saad (Computer Science) | Sarah (Environmental Science) |
|---|---|
| Pipeline, quality audit, models, app | Contact with the Landau modelling group; questions in DATA_REPORT.md |
| Evaluation design, baselines | Does the driver ranking / risk calendar make physical sense? |
| Figures, repository, reproducibility | Literature; environmental interpretation; definition of "high-loss day" |

A third team member on the Kaiserslautern side may join (approved by the supervisor).

## Limits

- **Simulations, not measurements.** The surrogate reproduces PRZM. Nothing here was checked against field data.
- **One pesticide and one crop.** Results hold for Flufenacet on winter cereals, sprayed between 15 Feb
  and 30 Apr or between 1 Oct and 30 Nov, with doses from 0.24 to 2.4 kg/ha (what the models were
  trained on, `models/varied/meta.json`). The advisor gives no answer outside these spray days and doses.
- **Field edge only.** What happens in streams is out of scope (agreed with the supervisor).
- **Daily resolution.** As in PRZM.
- **Two settings in the delivered simulations were wrong**, so all pesticide results are from a local
  re-run with corrected settings (5,609 fields; 1,335 fields cannot be calculated by PRZM and are
  missing). The corrections are not yet confirmed by the model owners.
- **Single years can be off:** over all held-out years the total loss is 0.985 times PRZM's, but in single
  unseen years it is between 0.950 and 1.082 times PRZM's (runs with varied dates and doses). For the
  runs sprayed on 1 March only it is 0.948, and 0.831 to 1.086 in single years
  (`results/varied/cv_summary.json`, `results/cv_summary.json`).
- **Ten years of regional weather.** The 740 weather files share the same storms, so there are far fewer
  independent weather events than rows. Scores differ noticeably from one held-out year to another.

## Deliverables

1. Data report with trusted subset and questions for the model owners
2. Surrogate model with evaluation against baselines
3. Driver ranking and risk calendar
4. Spray-day advisor prototype
5. Report, slides and re-runnable code in this repository
