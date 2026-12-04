"""Step 13 - draw the blinded alert audit (see docs/audit_coding_guide.md).

Samples `per_policy` alerts at random from each policy's 50-slot test queue
(Coverage-adjusted, risk-only Boosting, CUSUM). An alert chosen for more than one
policy is coded once and counts for each. A random subset is assigned to a second
rater so agreement can be measured. Raters see the reviews only - never the
policy, rank, score or event label.

Outputs in audit/:
  audit_packet.html   one card per item: feature-window and target-month reviews
  coding_sheet.csv    one row per (item, rater) to fill in
  audit_key.csv       item -> policies, outcome. DO NOT OPEN until coding is finished.

    python src/13_audit_sample.py
"""
import argparse
import html

import numpy as np
import pandas as pd

from utils import ROOT, load_config, load_table, resolve

POLICIES = ["Coverage-adjusted", "Boosting", "CUSUM"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--per-policy", type=int, default=30)
    ap.add_argument("--double", type=int, default=30, help="items coded by a second rater")
    ap.add_argument("--raters", default="A,B,C")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])
    raters = args.raters.split(",")
    q = pd.read_csv(resolve(cfg.get("results_dir", "results")) / "queue_top50.csv.gz",
                    parse_dates=["decision_date"])

    picks = []
    for p in POLICIES:
        sub = q[q.method.eq(p)]
        idx = rng.choice(len(sub), args.per_policy, replace=False)
        picks.append(sub.iloc[idx][["decision_date", "product_id", "outcome"]].assign(policy=p))
    picks = pd.concat(picks)
    items = (picks.groupby(["decision_date", "product_id"])
                  .agg(policies=("policy", lambda s: ";".join(sorted(s))), outcome=("outcome", "first"))
                  .reset_index().sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True))
    items["item_id"] = [f"I{i + 1:03d}" for i in range(len(items))]

    # rater assignment: round robin, plus a second rater (different person) for a random subset
    items["rater_1"] = [raters[i % len(raters)] for i in range(len(items))]
    dbl = rng.choice(len(items), min(args.double, len(items)), replace=False)
    items["rater_2"] = ""
    for i in dbl:
        r1 = raters.index(items.at[i, "rater_1"])
        items.at[i, "rater_2"] = raters[(r1 + 1) % len(raters)]

    rev = load_table(cfg["data"]["clean_reviews"], parse_dates=["date"])
    rev = rev[rev.product_id.isin(items.product_id)].copy()
    rev["title"], rev["text"] = rev.title.fillna("").astype(str), rev.text.fillna("").astype(str)
    P = cfg["windows"]["past_months"]

    cards = []
    for it in items.itertuples():
        r = rev[rev.product_id.eq(it.product_id)]
        d = it.decision_date
        past = r[(r.date >= d - pd.DateOffset(months=P)) & (r.date < d)].sort_values("date")
        fut = r[(r.date >= d) & (r.date < d + pd.DateOffset(months=1))].sort_values("date")

        def block(x, label):
            lines = [f"<h4>{label} ({len(x)} reviews)</h4>"]
            for v in x.head(20).itertuples():
                lines.append(f"<p><b>{int(v.rating)}&#9733;</b> {v.date:%d %b %Y} &mdash; <i>{html.escape(v.title[:120])}</i>. "
                             f"{html.escape(v.text[:450])}</p>")
            if len(x) > 20:
                lines.append(f"<p>&hellip; {len(x) - 20} more not shown</p>")
            return "\n".join(lines)
        cards.append(f"<div class='card'><h3>{it.item_id} &mdash; product {it.product_id}, alert on {d:%d %B %Y}</h3>"
                     f"{block(past, 'Before the alert (feature window)')}{block(fut, 'Month after the alert')}</div>")

    out = ROOT / "audit"
    out.mkdir(exist_ok=True)
    (out / "audit_packet.html").write_text(
        "<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;max-width:900px;margin:auto}"
        ".card{border:1px solid #ccc;padding:12px;margin:18px 0;border-radius:6px}p{margin:4px 0;font-size:14px}"
        "</style></head><body><h1>Alert audit packet</h1><p>Code each item on the coding sheet. Do not look up "
        "which method selected it.</p>" + "\n".join(cards) + "</body></html>", encoding="utf-8")
    sheet = pd.concat([items[["item_id", "rater_1"]].rename(columns={"rater_1": "rater"}),
                       items.loc[items.rater_2.ne(""), ["item_id", "rater_2"]].rename(columns={"rater_2": "rater"})])
    for c in ["issue_type (D/L/S/I/N/X)", "product_issue (1/0)", "evidence (short quote)", "minutes"]:
        sheet[c] = ""
    # never overwrite completed coding records that are already in audit/
    sheet_path, key_path = out / "coding_sheet.csv", out / "audit_key.csv"
    if sheet_path.exists() or key_path.exists():
        sheet_path, key_path = out / "coding_sheet_new.csv", out / "audit_key_new.csv"
        print("audit/coding_sheet.csv or audit_key.csv already exists; writing *_new.csv instead")
    sheet.sort_values(["rater", "item_id"]).to_csv(sheet_path, index=False)
    items.to_csv(key_path, index=False)
    print(f"{len(items)} unique items ({args.per_policy} per policy, overlaps merged); "
          f"{len(dbl)} double-coded; {len(sheet)} codings in total")
    print(sheet.rater.value_counts().to_string())


if __name__ == "__main__":
    main()
