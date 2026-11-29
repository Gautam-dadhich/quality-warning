"""Step 14 - analyse the completed alert audit.

Reads audit/coding_sheet.csv (filled in by the raters) and audit/audit_key.csv.
For each policy: share of alerts with a verified product or listing issue (D or L),
issue-type mix, minutes per alert and minutes per verified issue, with Wilson 95%
intervals. Agreement between raters is reported as Cohen's kappa on the
double-coded items. Where two raters disagree, the first rater's code is used.

Output: results/audit_summary.csv, results/audit_agreement.csv

    python src/14_audit_analysis.py
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from utils import ROOT, load_config, resolve


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    a = pd.read_csv(ROOT / "audit" / "coding_sheet.csv")
    key = pd.read_csv(ROOT / "audit" / "audit_key.csv")
    a.columns = ["item_id", "rater", "issue_type", "product_issue", "evidence", "minutes"]
    a["issue_type"] = a.issue_type.astype(str).str.strip().str.upper().str[0]
    if a.issue_type.isin(list("DLSINX")).mean() < 1:
        raise SystemExit("Every row needs an issue_type of D, L, S, I, N or X.")
    a["product_issue"] = a.issue_type.isin(["D", "L"]).astype(int)
    a["minutes"] = pd.to_numeric(a.minutes, errors="coerce")

    first = a.merge(key[["item_id", "rater_1"]], on="item_id")
    first = first[first.rater.eq(first.rater_1)].drop(columns="rater_1")
    second = a.merge(key[["item_id", "rater_2"]], on="item_id")
    second = second[second.rater.eq(second.rater_2)].drop(columns="rater_2")
    pair = first.merge(second, on="item_id", suffixes=("_1", "_2"))
    agree = pd.DataFrame([{
        "double_coded": len(pair),
        "kappa_issue_type": cohen_kappa_score(pair.issue_type_1, pair.issue_type_2) if len(pair) > 1 else np.nan,
        "kappa_product_issue": cohen_kappa_score(pair.product_issue_1, pair.product_issue_2) if len(pair) > 1 else np.nan,
        "raw_agreement_product_issue": (pair.product_issue_1 == pair.product_issue_2).mean()}])

    coded = first.merge(key, on="item_id")
    rows = []
    for policy in ["Coverage-adjusted", "Boosting", "CUSUM"]:
        s = coded[coded.policies.str.contains(policy, regex=False)]
        n, k = len(s), int(s.product_issue.sum())
        lo, hi = wilson(k, n)
        mins = s.minutes.sum()
        row = {"policy": policy, "alerts_coded": n, "verified_issue": k, "verified_share": k / n if n else np.nan,
               "ci_low": lo, "ci_high": hi, "mean_minutes_per_alert": s.minutes.mean(),
               "minutes_per_verified_issue": mins / k if k else np.nan}
        for t in "DLSINX":
            row[f"share_{t}"] = (s.issue_type == t).mean()
        rows.append(row)
    by_outcome = coded.groupby("outcome").agg(n=("item_id", "size"), verified_share=("product_issue", "mean"),
                                              mean_minutes=("minutes", "mean")).reset_index()
    summ = pd.DataFrame(rows)
    dest = resolve(cfg.get("results_dir", "results"))
    summ.to_csv(dest / "audit_summary.csv", index=False)
    by_outcome.to_csv(dest / "audit_by_outcome.csv", index=False)
    agree.to_csv(dest / "audit_agreement.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print("\nBy replay outcome (does a confirmed spike match a verified issue?):\n", by_outcome.round(3).to_string(index=False))
    print("\nAgreement:\n", agree.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
