"""Step 11 - repeat-case / reopening rules for the monthly queue.

Without a rule, the same product can take a slot every month. A quality team
opens one case per product, so we replay the queue under three rules, filling
any freed slot with the next-ranked eligible product:

  none       every month is ranked independently (the submitted replay)
  case       an alert opens a case for `cooldown_months`; while the case is open
             the product is skipped, unless it REOPENS because its feature-window
             low-rating share has risen by at least `reopen_increase` above the
             value when the case was opened (decision-time information only)
  once       a product is alerted at most once in the evaluation period

Settings come from case_rule in the config. Outputs (results_dir, suffix _val
for --period val): case_rules_summary.csv, case_rules_monthly.csv

    python src/11_case_rules.py [--period val] [--config ...]
"""
import argparse

import pandas as pd

from utils import load_config, resolve

POLICIES = ["Coverage-adjusted", "Boosting", "CUSUM", "Volume"]


def replay(df, score, cap, rule, cooldown, reopen):
    open_until, open_share, ever = {}, {}, set()
    rows = []
    for d, g in df.sort_values("decision_date").groupby("decision_date", sort=True):
        g = g.sort_values([score, "product_id"], ascending=[False, True])
        taken = 0
        for r in g.itertuples(index=False):
            if taken == cap:
                break
            p = r.product_id
            kind = "new" if p not in ever else "repeat"
            if rule == "once" and p in ever:
                continue
            if rule == "case" and p in open_until and d < open_until[p]:
                if r.low_share_past >= open_share[p] + reopen:
                    kind = "reopened"
                else:
                    continue
            if rule == "case" and kind == "repeat":
                kind = "new_case_after_close"
            ever.add(p)
            open_until[p] = d + pd.DateOffset(months=cooldown)
            open_share[p] = r.low_share_past
            outcome = "unknown" if pd.isna(r.label) else ("event" if r.label == 1 else "non_event")
            rows.append((d, p, kind, outcome))
            taken += 1
    return pd.DataFrame(rows, columns=["decision_date", "product_id", "alert_type", "outcome"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--period", choices=["test", "val"], default="test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cr = cfg.get("case_rule", {"cooldown_months": 3, "reopen_increase": 0.10, "capacities": [50]})
    suffix = "_val" if args.period == "val" else ""
    dest = resolve(cfg.get("results_dir", "results"))
    df = pd.read_csv(dest / f"queue_scores{suffix}.csv.gz", parse_dates=["decision_date"])

    summary, monthly = [], []
    for policy in POLICIES:
        for cap in cr.get("capacities", [50]):
            for rule in ["none", "case", "once"]:
                a = replay(df, policy, cap, rule, cr["cooldown_months"], cr["reopen_increase"])
                k = a.outcome.value_counts()
                ev, ne, un = k.get("event", 0), k.get("non_event", 0), k.get("unknown", 0)
                t = a.alert_type.value_counts()
                summary.append({
                    "policy": policy, "cap": cap, "rule": rule, "issued": len(a),
                    "distinct_products": a.product_id.nunique(),
                    "first_alerts": t.get("new", 0), "reopened": t.get("reopened", 0),
                    "repeat_alerts": len(a) - t.get("new", 0),
                    "confirmed": ev, "observable_non_event": ne, "unknown": un,
                    "verified_yield": ev / len(a), "observable_precision": ev / max(ev + ne, 1),
                    "products_with_confirmed_spike": a.loc[a.outcome.eq("event"), "product_id"].nunique()})
                m = pd.crosstab(a.decision_date, a.outcome).reindex(
                    columns=["event", "non_event", "unknown"], fill_value=0).reset_index()
                monthly.append(m.assign(method=policy, cap=cap, rule=rule))
    s = pd.DataFrame(summary)
    s.to_csv(dest / f"case_rules_summary{suffix}.csv", index=False)
    pd.concat(monthly, ignore_index=True).to_csv(dest / f"case_rules_monthly{suffix}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Case rule: cooldown {cr['cooldown_months']} months, reopen if low share rises "
          f">= {cr['reopen_increase']:.2f}")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
