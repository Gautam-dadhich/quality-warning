#!/usr/bin/env bash
# End-to-end smoke test on synthetic data: no download, about 2 minutes.
# Run from the repository root:  bash tests/run_smoke_test.sh
set -euo pipefail
C=tests/config_synthetic.yaml
python tests/make_synthetic.py
python src/02_build_windows.py   --config $C
python src/03_label_report.py    --config $C
python tests/test_windows.py     --config $C
python src/04_features.py        --config $C
python tests/test_features.py    --config $C
python src/05_baselines.py       --config $C
python src/06_models.py          --config $C
python src/04_features.py        --config $C --decision-queue --with-text
python src/08_decision_queue.py  --config $C
python src/08_decision_queue.py  --config $C --period val
python src/09_warning_time.py    --config $C
python src/10_decision_time_benchmark.py --config $C
python src/11_case_rules.py      --config $C
python src/11_case_rules.py      --config $C --period val
python src/12_endpoints.py       --config $C
python src/12_endpoints.py       --config $C --period val
echo "SMOKE TEST PASSED - outputs in tests/tmp/results/"
