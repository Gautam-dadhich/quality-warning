"""Step 14 - analyse the alert audit: AI-assisted coding with human verification.

Inputs in audit/:
  coding_sheet.csv        AI first-pass codes for every sampled item (rater_type = AI);
                          items listed twice measure the AI's self-consistency only
  coding_sheet_human.csv  independent, timed human codes for a random subset of items,
                          made without looking at the AI codes
  audit_key.csv           item -> policies that selected it, replay outcome

Reports
  * AI-coded verified-issue share (issue type D or L) per policy, Wilson 95% CI
  * human-coded verified share on the verified subset, overall and per policy
  * AI-vs-human agreement (Cohen's kappa, raw agreement, AI over- and under-calls)
  * human-calibrated issue share per policy (AI share corrected with the AI's
    error rates on the human-coded subset)
  * analyst reading time from the human timer (elapsed_seconds): per alert, per
    human-verified issue, and for a 50-alert monthly queue at the mean
  * --exclude-rater X repeats the analysis without one human rater (sensitivity)
  * verified share by replay outcome (confirmed spike / non-event / unknown)

Outputs (results_dir): audit_summary.csv, audit_agreement.csv, audit_by_outcome.csv

    python src/14_audit_analysis.py
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from utils import ROOT, load_config, resolve

POLICIES = ["Coverage-adjusted", "Boosting", "CUSUM"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def read_codes(path):
    raw = pd.read_csv(path, dtype=str)
    a = raw.iloc[:, :6].copy()
    a.columns = ["item_id", "rater", "issue_type", "product_issue", "evidence", "minutes"]
    a["seconds"] = pd.to_numeric(raw["elapsed_seconds"], errors="coerce") if "elapsed_seconds" in raw else np.nan
    a["issue_type"] = a.issue_type.fillna("").str.strip().str.upper().str[:1]
    bad = ~a.issue_type.isin(list("DLSINX"))
    if bad.any():
        raise SystemExit(f"{path.name}: rows without a valid issue_type (D/L/S/I/N/X): "
                         f"{', '.join(a.loc[bad, 'item_id'])}")
    a["product_issue"] = a.issue_type.isin(["D", "L"]).astype(int)
    a["minutes"] = pd.to_numeric(a.minutes, errors="coerce")
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--exclude-rater", default=None, help="sensitivity: drop one human rater")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = ROOT / "audit"
    key = pd.read_csv(d / "audit_key.csv")
    ai_all = read_codes(d / "coding_sheet.csv")
    human = read_codes(d / "coding_sheet_human.csv")
    suffix = ""
    if args.exclude_rater:
        human = human[human.rater.str.strip() != args.exclude_rater]
        suffix = f"_without_{args.exclude_rater}"

    # AI self-consistency on items it coded twice
    dup = ai_all[ai_all.item_id.duplicated(keep=False)].groupby("item_id").issue_type.agg(lambda x: x.nunique() == 1)
    ai = ai_all.drop_duplicates("item_id", keep="first").merge(key, on="item_id", validate="one_to_one")

    # AI vs human on the verified subset
    pair = ai[["item_id", "issue_type", "product_issue"]].merge(
        human[["item_id", "issue_type", "product_issue", "minutes", "seconds"]], on="item_id", suffixes=("_ai", "_human"))
    n_h = len(pair)
    over = int(((pair.product_issue_ai == 1) & (pair.product_issue_human == 0)).sum())
    under = int(((pair.product_issue_ai == 0) & (pair.product_issue_human == 1)).sum())
    ai_pos = int(pair.product_issue_ai.sum())
    ai_neg = n_h - ai_pos
    p_issue_given_ai1 = (ai_pos - over) / ai_pos if ai_pos else np.nan
    p_issue_given_ai0 = under / ai_neg if ai_neg else 0.0
    sec = pair.seconds
    agree = pd.DataFrame([{
        "items_ai": len(ai), "ai_repeat_items": len(dup), "ai_repeat_identical": int(dup.sum()),
        "items_human_verified": n_h,
        "kappa_issue_type": cohen_kappa_score(pair.issue_type_ai, pair.issue_type_human),
        "kappa_product_issue": cohen_kappa_score(pair.product_issue_ai, pair.product_issue_human),
        "raw_agreement_product_issue": (pair.product_issue_ai == pair.product_issue_human).mean(),
        "ai_overcalls": over, "ai_undercalls": under,
        "precision_of_ai_issue_calls": (ai_pos - over) / ai_pos if ai_pos else np.nan,
        "human_verified_share": pair.product_issue_human.mean(),
        "ai_verified_share_same_items": pair.product_issue_ai.mean(),
        "human_minutes_mean": pair.minutes.mean(), "human_minutes_median": pair.minutes.median(),
        "human_minutes_per_verified_issue": pair.minutes.sum() / max(pair.product_issue_human.sum(), 1),
        "human_seconds_median": sec.median(), "human_seconds_mean": sec.mean(),
        "human_seconds_q1": sec.quantile(0.25), "human_seconds_q3": sec.quantile(0.75),
        "human_minutes_total": sec.sum() / 60,
        "human_seconds_per_verified_issue": sec.sum() / max(pair.product_issue_human.sum(), 1),
        "minutes_for_50_alert_queue_at_mean": 50 * sec.mean() / 60}])

    hum = human[["item_id", "product_issue", "minutes"]].merge(key, on="item_id")
    m_alert = pair.minutes.mean()
    rows = []
    for p in POLICIES:
        s = ai[ai.policies.str.contains(p, regex=False)]
        n, k = len(s), int(s.product_issue.sum())
        lo, hi = wilson(k, n)
        h = hum[hum.policies.str.contains(p, regex=False)]
        rows.append({
            "policy": p, "alerts_coded_ai": n, "ai_verified": k, "ai_verified_share": k / n if n else np.nan,
            "ai_ci_low": lo, "ai_ci_high": hi,
            "human_items": len(h), "human_verified_share": h.product_issue.mean() if len(h) else np.nan,
            "human_calibrated_share": (k / n) * p_issue_given_ai1 + (1 - k / n) * p_issue_given_ai0 if n else np.nan,
            # analyst time: measured human minutes per alert, divided by the verified share
            "minutes_per_verified_issue_ai_share": m_alert / (k / n) if k else np.nan,
            **{f"share_{t}": (s.issue_type == t).mean() for t in "DLSINX"}})
    summ = pd.DataFrame(rows)
    by_outcome = ai.groupby("outcome").agg(n=("item_id", "size"), ai_verified_share=("product_issue", "mean")).reset_index()

    dest = resolve(cfg.get("results_dir", "results"))
    summ.to_csv(dest / f"audit_summary{suffix}.csv", index=False)
    agree.to_csv(dest / f"audit_agreement{suffix}.csv", index=False)
    if not suffix:
        by_outcome.to_csv(dest / "audit_by_outcome.csv", index=False)
    pd.set_option("display.width", 220)
    print("Per policy (AI codes on all items; human share on the verified subset):")
    print(summ.round(3).to_string(index=False))
    print("\nAI vs human agreement and analyst time:")
    print(agree.T.round(3).to_string(header=False))
    print("\nBy replay outcome:\n", by_outcome.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
