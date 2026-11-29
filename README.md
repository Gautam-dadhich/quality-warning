# Early Warning of Product Quality Problems from Customer Reviews: Which Products Should a Quality Team Investigate First?

AMLBT course project — Goa Institute of Management, Big Data Analytics.
Parth Arya, Vijay Krishna, Gautam Dadhich.

Code and archived results for the paper of the same title.
The project ranks Amazon Appliances products each month for investigation by a
quality team, using only review information available on the decision date, and
counts every alert slot, including alerts whose outcome cannot be observed
because too few reviews arrive in the following month.

## Data access

Amazon Reviews'23 (Hou et al., 2024), categories **Appliances** (main study) and
**Musical_Instruments** (pre-registered transfer check). Source:
https://amazon-reviews-2023.github.io/. The raw files are public but are **not**
redistributed here; `src/01_download.py` fetches them from the official McAuley Lab
mirrors (no account needed) and checks the Appliances file against SHA-256
`150f209befceaa6f837abc997065b2d251034bbbda19bebc4ad56dac779730c2`.
If the download fails, save the category's "review" file from the dataset page as
`data/raw/<Category>.jsonl.gz`. Everything else is rebuilt by the scripts.

## Setup

```bash
git clone https://github.com/Gautam-dadhich/quality-warning.git
cd quality-warning
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash tests/run_smoke_test.sh        # optional: whole pipeline on synthetic data, ~2 min, no download
```

Pinned versions were verified with the smoke test on Python 3.13. Each real-data
run writes its own versions and hardware to `results/environment.txt`. All
thresholds, windows, split dates and seeds are in `config.yaml`.

## Reproduce the paper

Steps 1–2 need about 10 GB RAM (free Google Colab is enough).

### 1. Build the data (Appliances)

```bash
python src/01_download.py
python src/02_build_windows.py
python src/03_label_report.py
python tests/test_windows.py                     # leakage / window-sum checks
python src/04_features.py --decision-queue --with-text
```

### 2. Decision-date queue and benchmark (Appliances, test months 2022 – Sep 2023)

```bash
python src/08_decision_queue.py                  # 50-slot replay, capacities 10/50/100/200
python src/09_warning_time.py                    # time to confirmation
python src/10_decision_time_benchmark.py         # all 9 methods, identical decision-time features
python src/11_case_rules.py                      # repeat-case / reopening rule
python src/12_endpoints.py                       # block-bootstrap endpoints
```

No model in steps 2–3 uses helpful votes (their snapshot values post-date the
decision dates).

### 3. Pre-registered checks of the frozen policy ([`PROTOCOL.md`](PROTOCOL.md))

```bash
# primary: unused category, nothing tuned
python src/01_download.py        --config config_musical.yaml
python src/02_build_windows.py   --config config_musical.yaml
python src/04_features.py        --config config_musical.yaml --decision-queue
python src/08_decision_queue.py  --config config_musical.yaml
python src/11_case_rules.py      --config config_musical.yaml
python src/12_endpoints.py       --config config_musical.yaml
# secondary: Appliances 2021, frozen settings
python src/08_decision_queue.py --period val
python src/11_case_rules.py     --period val
python src/12_endpoints.py      --period val
```

### 4. Blinded alert audit (analyst time and verified issues)

```bash
python src/13_audit_sample.py      # audit/audit_packet.html + audit/coding_sheet.csv
# raters code the sheet by hand, following docs/audit_coding_guide.md
# (the packet holds raw review text, so it is git-ignored; rebuild it with step 13)
python src/14_audit_analysis.py    # results/audit_summary.csv, audit_agreement.csv
```

### 5. Archived benchmark of the earlier report (helpful votes included)

```bash
python src/04_features.py
python tests/test_features.py
python src/05_baselines.py
python src/06_models.py
```

This benchmark used `helpful_mean_past`, built from snapshot helpful-vote counts
that include votes cast after the decision date. It is kept for transparency and
superseded by step 2 (`decision_time_benchmark.csv`).

## Where each result in the paper comes from

| Paper item | File in `results/` |
|---|---|
| Table I (cohort by period) | `label_counts_by_split.csv` |
| Decision-time benchmark (no helpful votes) | `decision_time_benchmark.csv`, `decision_time_paired.csv` |
| Archived benchmark (earlier report) | `main_results.csv` |
| Table III (50-slot replay) | `queue_summary.csv`, rows with `cap = 50` |
| Table IV (capacity) | `queue_summary.csv`, all caps |
| Table V (1 January 2022 ledger) | `queue_top50.csv.gz` |
| Fig. 1 (monthly outcomes) | `queue_monthly.csv`, `cap = 50` |
| Fig. 2 (yield vs. precision) | `queue_summary.csv`, `cap = 50` |
| Fig. 3 (time to confirmation) | `warning_days.csv`, method `Coverage-adjusted` |
| 388 / 170 distinct products | `queue_top50.csv.gz` |
| Case / reopening rule | `case_rules_summary.csv` |
| Endpoints E1–E4 | `endpoints.csv`, `endpoints_val.csv`, `transfer_musical/endpoints.csv` |
| Transfer category | `transfer_musical/queue_summary.csv` |
| 2021 replay | `queue_summary_val.csv` |
| Alert audit | `audit_summary.csv`, `audit_by_outcome.csv`, `audit_agreement.csv` |

**Checks** (Section VII-A of the paper): each policy in `queue_top50.csv.gz` has
50 distinct product IDs on each of 21 decision dates; grouping the ledger by
`outcome` reproduces Table III; `warning_days.csv` has 264 `Coverage-adjusted`
rows with a median of 17 days.

**Time to confirmation** (`days` in `warning_days.csv`) is the number of days
from the decision date to the first day on which the event criteria were met and
stayed met through month-end. Because the outcome window is the month that begins
on the decision date, it cannot exceed about 30 days; it measures how quickly
confirming reviews arrived, not how far ahead of a problem the alert came.

## Method summary

| Element | Definition (defaults in `config.yaml`) |
|---|---|
| Unit | product (`parent_asin`) × decision month *m* (first day of month) |
| Feature window | the 2 full calendar months before *m* |
| Target window | calendar month *m* |
| Low rating | 1–2 stars |
| Scorable | ≥ 5 reviews in the feature window |
| Labelled | ≥ 5 reviews in the target window (otherwise unresolved in the decision-date replay) |
| Positive event | target low-rating share ≥ 30 % **and** ≥ 10 pp above feature-window share |
| Split | chronological by decision month: train ≤ 2020-12, val 2021, test ≥ 2022-01 |

Columns prefixed `fut_` are used **only** to build the label and are never model inputs.
If `future_months > 1`, leave a gap of `future_months − 1` months between train and val
(the test script prints a reminder).

## Repository layout

```
config.yaml              all parameters (Appliances)
config_musical.yaml      frozen transfer configuration
PROTOCOL.md              pre-registered frozen policy, data and hypotheses
src/
  01_download.py         fetch raw data
  02_build_windows.py    clean reviews, build product-month windows, labels, split
  03_label_report.py     label feasibility, sensitivity grid, dataset profile
  04_features.py         aspect / change / CUSUM features + per-window text documents
                         (--decision-queue: all past-eligible windows, incl. unknown outcomes)
  05_baselines.py        rolling-rating rules and CUSUM baseline
  06_models.py           ML models + feature-set ablation, importances, predictions
  07_figures.py          figures for the earlier report version
  08_decision_queue.py   decision-date replay: risk, coverage-adjusted, CUSUM, volume, low prior share
  09_warning_time.py     time to confirmation for confirmed alerts
  10_decision_time_benchmark.py  all methods on identical decision-time features
  11_case_rules.py       repeat-case / reopening rules
  12_endpoints.py        pre-registered endpoints, block bootstrap
  13_audit_sample.py     blinded alert audit sample
  14_audit_analysis.py   audit results, rater agreement
  aspects.py             complaint-aspect regex lexicon (8 aspects)
  evaluation.py          shared metrics (PR-AUC, P@top10%, capacity, val-tuned F1, bootstrap CI)
  labels.py              single definition of the target
  utils.py               config + I/O helpers
tests/
  make_synthetic.py      synthetic data in the Reviews'23 schema with planted episodes
  test_windows.py        brute-force recount + leakage/structure assertions
  test_features.py       brute-force check of aspect, change and CUSUM features
  run_smoke_test.sh      whole pipeline on synthetic data
docs/data_dictionary.md  every column explained
docs/audit_coding_guide.md  how raters code the audit
results/                 generated tables (CSV) and figures
```

## AI use

AI tools (Anthropic's Claude and OpenAI's Codex) were used in this project. For
the original pipeline, AI helped draft parts of the code and tests. For the
decision-date extension, AI assisted in designing, coding, running and writing
it. All code was run and checked by the team, and every number in the paper was
verified against the files in `results/`. See the AI Use Declaration in the paper.
