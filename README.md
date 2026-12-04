# Early Warning of Product Quality Problems from Customer Reviews: Which Products Should a Quality Team Investigate First?

AMLBT course project — Goa Institute of Management, Big Data Analytics.
Parth Arya, Vijay Krishna, Gautam Dadhich.

[Read the six-page manuscript](paper/Quality_Warning_Report.pdf) · [Evaluation protocol](PROTOCOL.md) · [Reproduction instructions](#reproduce-the-paper)

The quality team has 50 investigation slots per month. The project ranks
products using decision-date review information and counts every slot, including
alerts with too few follow-up reviews to determine the outcome. The manuscript
reports an exploratory Appliances replay and a transfer evaluation in Musical
Instruments. Their headline coverage-adjusted versus risk-only counts are
259 versus 152 and 229 versus 137, respectively.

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

The core dependency pins match Section VII of the manuscript. The synthetic
smoke test passed on Python 3.12.16 with these pins. The manuscript reports
Python 3.13.18 for its original runs. Each real-data run records versions and
hardware in `results/environment.txt`. Thresholds, windows, split dates and
seeds are in `config.yaml`.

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

### 4. Blinded alert audit

```bash
python src/13_audit_sample.py
```

The sampling script creates an audit packet and a blank coding sheet. The
coding guide is in [docs/audit_coding_guide.md](docs/audit_coding_guide.md).
Section V-E of the paper reports the completed study. Reproducing that study
requires the original completed human and AI ratings and timing records.
A freshly generated packet does not contain those records. Step 14 summarizes
a completed sheet using its accompanying key.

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

| Paper item | Generated files |
|---|---|
| Table I (Appliances benchmark and test queue) | `decision_time_benchmark.csv`, `decision_time_paired.csv`, `queue_summary.csv` |
| Table II (Musical Instruments and Appliances 2021) | `transfer_musical/queue_summary.csv`, `queue_summary_val.csv` |
| Table III (endpoints E1–E4) | `transfer_musical/endpoints.csv`, `endpoints_val.csv`, `endpoints.csv` |
| Table IV (repeat-case analysis) | `case_rules_summary.csv` and the corresponding files for Musical Instruments and Appliances 2021 |
| Figures 1–3 (monthly outcomes and policy comparisons) | `queue_monthly.csv` and the queue summaries for each evaluation |
| Section V-E (alert audit) | Completed coding and timing records from the original audit |
| Section V-F (time to confirmation) | `warning_days.csv`, rows for `Coverage-adjusted` |

The original V2 replay is preserved at [commit d229a01](https://github.com/Gautam-dadhich/quality-warning/tree/d229a0168ab7e1713642f19b647c3ed0a8fe9905/results).
Its 264 coverage-adjusted and 143 risk-only hits belong to that submission.
For the final paper, the coverage-adjusted Appliances ledger is expected to
contain 259 confirmed spikes. The median time to confirmation is 17 days from
the decision date to the first day the event criteria were met and stayed met
through month-end.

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

Claude and Codex assisted with parts of the original pipeline and tests. AI
also assisted with the design, implementation, execution and writing of the
decision-date extension. This repository update used AI assistance to rerun
the published scripts and compare their outputs with the manuscript. See the
manuscript for the study's AI use declaration.
