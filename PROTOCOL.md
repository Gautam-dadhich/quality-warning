# Frozen evaluation protocol for the decision-date queue

This file fixes the queue policy, the evaluation data and the hypotheses **before**
the confirmatory runs. It is committed to the public repository before any of the
runs below are executed; the commit timestamp is the record of pre-registration.
After that commit, this file, `config_musical.yaml` and `src/08`, `src/11`,
`src/12` are not changed. Any deviation is reported in the paper.

## Why

The coverage-adjusted queue in the submitted report was designed after the
Appliances test months (2022 – Sep 2023) had been seen. Its results there are
exploratory. The runs below test the same frozen policy on data that played no
part in designing it.

## The frozen policy

| Item | Fixed value |
|---|---|
| Unit | product (`parent_asin`) on the first day of a month |
| Eligibility | ≥ 5 reviews in the two preceding full months |
| Inputs | structured features without helpful votes, plus 27 complaint-aspect features (`decision_features` in `src/08_decision_queue.py`) |
| Risk model r(x) | histogram gradient boosting, learning rate 0.05, 15 leaves, 300 iterations, L2 = 1, no early stopping, seed 42; fitted on labelled training windows |
| Coverage model | same settings; target = at least 5 reviews in the target month; fitted on all eligible training windows |
| Ranking score | q(x) = P(observable \| x) × r(x) ("Coverage-adjusted") |
| Queue | top K per month, ties broken by product ID; K = 50 (main), 10/100/200 (capacity checks) |
| Comparators | risk-only boosting r(x); CUSUM with slack k = 0.05; recent volume |
| Outcome | event if target month has ≥ 5 reviews, low-rating share ≥ 30 % and ≥ 10 pp above the feature-window share; unknown if < 5 reviews |
| Case rule | an alert opens a case for 3 months; reopen early if the feature-window low share rises ≥ 10 pp above its value at opening |
| Training years | 2014 – 2020; nothing is tuned on the evaluation data |

## Evaluation data

1. **Primary – unused category.** Amazon Reviews'23 `Musical_Instruments`
   (`config_musical.yaml`), evaluation months January 2022 – September 2023,
   models trained on 2014 – 2020 of the same category. This category was not
   downloaded, inspected or used before this protocol was committed. If its
   download fails, `Industrial_and_Scientific` is used instead, with no other change.
2. **Secondary – unused period for the queue.** Appliances, 2021 (`--period val`),
   models trained on 2014 – 2020. The queue policy was never replayed on 2021, but
   2021 validation AP was used to pick 15 leaves and k = 0.05, so this check is
   weaker than the primary one and is reported as secondary.

## Endpoints and hypotheses (K = 50, all evaluation months)

| ID | Quantity | Hypothesis |
|---|---|---|
| E1 (primary) | confirmed spikes per month, Coverage-adjusted − CUSUM | > 0 |
| E2 | verified yield (all slots), Coverage-adjusted − risk-only | > 0 |
| E3 | observable precision, risk-only − Coverage-adjusted | > 0 (expected trade-off) |
| E4 | E1 under the case rule | > 0 |

Intervals: paired circular block bootstrap over decision months, 3-month blocks,
5,000 draws, seed 42. A hypothesis is **supported** only if the whole 95 %
interval lies above zero. All three counts (confirmed, observable non-event,
unknown) are reported for every policy, whatever the result.

## Commands (run only after this file is committed)

```bash
# primary: unused category
python src/01_download.py            --config config_musical.yaml
python src/02_build_windows.py       --config config_musical.yaml
python src/04_features.py            --config config_musical.yaml --decision-queue
python src/08_decision_queue.py      --config config_musical.yaml
python src/11_case_rules.py          --config config_musical.yaml
python src/12_endpoints.py           --config config_musical.yaml
# secondary: Appliances 2021
python src/08_decision_queue.py      --period val
python src/11_case_rules.py          --period val
python src/12_endpoints.py           --period val
```

Results are written to `results/transfer_musical/` and `results/*_val.csv`.

## Post-registration note (added 4 December 2026)

Everything above this note is unchanged from revision
[cd788c7](https://github.com/Gautam-dadhich/quality-warning/tree/cd788c7)
(29 November 2026), which fixed the settings in `config.yaml` and
`config_musical.yaml`. At that revision `src/11_case_rules.py` and
`src/12_endpoints.py` did not yet exist, and `src/08_decision_queue.py` could not
yet read the frozen settings. These scripts were committed at
[47fa589](https://github.com/Gautam-dadhich/quality-warning/tree/47fa589)
(30 November 2026), before the confirmatory runs; neither configuration file
changed ([comparison](https://github.com/Gautam-dadhich/quality-warning/compare/cd788c7...47fa589)).
The paper reports this as a deviation, together with the use of the second
download host. Commit dates record uploads, not when outputs were viewed.
