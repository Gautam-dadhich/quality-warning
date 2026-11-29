"""Step 8 - decision-date replay: rank every eligible product each month, then join outcomes.

Default (config.yaml, queue_policy.frozen = false): reproduces the submitted
Appliances test replay - boosting leaves and the CUSUM comparator are chosen on
the 2021 validation year.

Frozen mode (queue_policy.frozen = true, used for the pre-registered checks in
PROTOCOL.md): every setting comes from queue_policy in the config and nothing is
tuned on the evaluation data.

    python src/08_decision_queue.py                                   # submitted replay (test)
    python src/08_decision_queue.py --period val                      # frozen replay on 2021
    python src/08_decision_queue.py --config config_musical.yaml      # frozen transfer category

Outputs in results_dir (suffix _val for --period val):
    queue_scores.csv.gz   every eligible window in the period, all policy scores, outcome
    queue_monthly.csv     monthly outcome counts per policy and capacity
    queue_summary.csv     totals, verified yield, observable precision
    queue_top50.csv.gz    the 50-slot ledgers
    environment.txt       library versions and hardware of the run
"""
import argparse
import os
import platform
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from utils import load_config, load_table, resolve

models = import_module("06_models")
KEY = ["decision_date", "product_id"]
POLICIES = ["Boosting", "Coverage-adjusted", "CUSUM", "Volume", "Low prior share"]


def evaluate_queue(scores, outcomes, score, cap):
    # Product ID breaks ties deterministically, without reference to the outcome.
    ranked = scores[KEY + [score]].sort_values(
        ["decision_date", score, "product_id"], ascending=[True, False, True])
    alerts = ranked.groupby("decision_date", sort=False).head(cap).copy()
    alerts["rank"] = alerts.groupby("decision_date").cumcount() + 1
    alerts = alerts.merge(outcomes, on=KEY, validate="one_to_one", how="left")
    alerts["method"] = score
    alerts = alerts.rename(columns={score: "score"})
    alerts["outcome"] = alerts.label.map({1: "event", 0: "non_event"}).fillna("unknown")
    return alerts


def write_environment(dest):
    import sklearn
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        mem = float("nan")
    (dest / "environment.txt").write_text(
        f"python {platform.python_version()}\npandas {pd.__version__}\nnumpy {np.__version__}\n"
        f"scikit-learn {sklearn.__version__}\nos {platform.platform()}\ncpus {os.cpu_count()}\n"
        f"ram_gb {mem:.1f}\n")


def decision_features(df, cfg):
    """Identical decision-time inputs for every model: no snapshot helpful votes."""
    cusum = sorted(c for c in df if c.startswith("cusum_k"))
    structured = [c for c in models.STRUCTURED if c != "helpful_mean_past"] + cusum
    aspects = sorted(c for c in df if c.startswith("asp_"))
    return structured, aspects, cusum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--period", choices=["test", "val"], default="test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    qp = cfg.get("queue_policy", {})
    frozen = bool(qp.get("frozen", False)) or args.period == "val"
    caps = qp.get("capacities", [10, 50, 100, 200])
    suffix = "_val" if args.period == "val" else ""

    df = load_table(cfg["features"]["features_table"] + "_queue", parse_dates=["decision_date"])
    if df.duplicated(KEY).any() or (df.n_past < cfg["label"]["min_past_reviews"]).any():
        raise ValueError("Invalid decision-time cohort")
    tr = df.split.eq("train") & df.label.notna()
    va = df.split.eq("val") & df.label.notna()
    ev = df.split.eq(args.period)
    structured, aspects, cusum = decision_features(df, cfg)
    X = models.numeric_matrix(df, structured + aspects)

    scores = df.loc[ev, KEY].copy()
    if frozen:
        comparator = qp["cusum_comparator"]
        chosen = HistGradientBoostingClassifier(**qp["hgb_params"], l2_regularization=1,
                                                early_stopping=False, random_state=cfg["seed"])
        chosen.fit(X[tr], df.loc[tr, "label"])
        note = "frozen settings from queue_policy"
    else:
        y = df.loc[va, "label"]
        comparator = max(cusum, key=lambda c: average_precision_score(y, df.loc[va, c]))
        best_ap = -np.inf
        for params in cfg["models"]["hgb_grid"]:
            model = HistGradientBoostingClassifier(**params, l2_regularization=1, early_stopping=False,
                                                   random_state=cfg["seed"]).fit(X[tr], df.loc[tr, "label"])
            ap = average_precision_score(y, model.predict_proba(X[va])[:, 1])
            if ap > best_ap:
                best_ap, chosen = ap, model
        note = f"validation-tuned (validation AP {best_ap:.4f})"

    scores["CUSUM"] = df.loc[ev, comparator]
    scores["Volume"] = df.loc[ev, "n_past"]
    # This direction can exploit the headroom inherent in a change-from-baseline label.
    scores["Low prior share"] = -df.loc[ev, "low_share_past"]
    scores["Boosting"] = chosen.predict_proba(X[ev])[:, 1]
    # P(verifiable event) = P(observable | history) x P(event | observable, history).
    all_train = df.split.eq("train")
    coverage = HistGradientBoostingClassifier(**chosen.get_params()).fit(
        X[all_train], df.loc[all_train, "label"].notna().astype(int))
    scores["P(observable)"] = coverage.predict_proba(X[ev])[:, 1]
    scores["Coverage-adjusted"] = scores["Boosting"] * scores["P(observable)"]

    dest = resolve(cfg.get("results_dir", "results"))
    dest.mkdir(parents=True, exist_ok=True)
    outcomes = df.loc[ev, KEY + ["label"]]
    full = scores.merge(df.loc[ev, KEY + ["label", "n_past", "low_share_past"]], on=KEY, validate="one_to_one")
    full.to_csv(dest / f"queue_scores{suffix}.csv.gz", index=False)

    outputs, monthly = [], []
    for method in POLICIES:
        for cap in caps:
            alerts = evaluate_queue(scores, outcomes, method, cap)
            counts = pd.crosstab(alerts.decision_date, alerts.outcome).reindex(
                columns=["event", "non_event", "unknown"], fill_value=0)
            monthly.append(counts.assign(method=method, cap=cap).reset_index())
            if cap == 50:
                outputs.append(alerts)
    monthly = pd.concat(monthly, ignore_index=True)
    monthly.to_csv(dest / f"queue_monthly{suffix}.csv", index=False)
    pd.concat(outputs, ignore_index=True).to_csv(dest / f"queue_top50{suffix}.csv.gz", index=False)
    sums = monthly.groupby(["method", "cap"])[["event", "non_event", "unknown"]].sum()
    sums["issued"] = sums.sum(axis=1)
    sums["verified_yield"] = sums.event / sums.issued
    sums["precision_observed"] = sums.event / (sums.event + sums.non_event)
    sums.to_csv(dest / f"queue_summary{suffix}.csv")
    write_environment(dest)
    print(f"Category {cfg['data']['category']}, period {args.period}: {note}; "
          f"leaves {chosen.max_leaf_nodes}; comparator {comparator}")
    print(sums.xs(50, level="cap"))
    print(f"Eligible windows: {ev.sum()}, observable: {outcomes.label.notna().sum()}, "
          f"months: {df.loc[ev, 'decision_date'].nunique()}")


if __name__ == "__main__":
    main()
