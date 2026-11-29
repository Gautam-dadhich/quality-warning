"""Step 12 - pre-registered endpoints (see PROTOCOL.md), with a paired circular
block bootstrap over decision months (block length and draws from the config).

  E1 primary  confirmed spikes per month, Coverage-adjusted minus CUSUM, K=50       (> 0)
  E2          verified yield, Coverage-adjusted minus risk-only Boosting, K=50       (> 0)
  E3          observable precision, risk-only Boosting minus Coverage-adjusted, K=50 (> 0)
  E4          E1 under the case/reopening rule                                       (> 0)

A hypothesis counts as supported only if the whole 95% interval lies above zero.
Output: endpoints{suffix}.csv in results_dir.

    python src/12_endpoints.py [--period val] [--config ...]
"""
import argparse

import numpy as np
import pandas as pd

from utils import load_config, resolve


def wide(m, method):
    x = m[m.method.eq(method)].set_index("decision_date")[["event", "non_event", "unknown"]]
    return x.sort_index()


def stat(name, a, b):
    if name == "hits":
        return a.event.sum() / len(a) - b.event.sum() / len(b)
    if name == "yield":
        return a.event.sum() / a.values.sum() - b.event.sum() / b.values.sum()
    if name == "precision":
        return a.event.sum() / (a.event.sum() + a.non_event.sum()) - b.event.sum() / (b.event.sum() + b.non_event.sum())


def block_boot(a, b, name, block, draws, seed):
    rng = np.random.default_rng(seed)
    n = len(a)
    nb = int(np.ceil(n / block))
    out = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n, nb)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        out[i] = stat(name, a.iloc[idx], b.iloc[idx])
    return np.percentile(out, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--period", choices=["test", "val"], default="test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    bs = cfg.get("endpoints", {"block_months": 3, "draws": 5000})
    suffix = "_val" if args.period == "val" else ""
    dest = resolve(cfg.get("results_dir", "results"))
    qm = pd.read_csv(dest / f"queue_monthly{suffix}.csv", parse_dates=["decision_date"])
    qm = qm[qm.cap.eq(50)]
    cm = pd.read_csv(dest / f"case_rules_monthly{suffix}.csv", parse_dates=["decision_date"])
    cm = cm[cm.cap.eq(50) & cm.rule.eq("case")]

    specs = [("E1", "hits", qm, "Coverage-adjusted", "CUSUM"),
             ("E2", "yield", qm, "Coverage-adjusted", "Boosting"),
             ("E3", "precision", qm, "Boosting", "Coverage-adjusted"),
             ("E4", "hits", cm, "Coverage-adjusted", "CUSUM")]
    rows = []
    for eid, name, m, a_name, b_name in specs:
        a, b = wide(m, a_name), wide(m, b_name)
        months = a.index.union(b.index)
        a, b = a.reindex(months, fill_value=0), b.reindex(months, fill_value=0)
        est = stat(name, a, b)
        lo, hi = block_boot(a, b, name, bs["block_months"], bs["draws"], cfg["seed"])
        rows.append({"endpoint": eid, "metric": name, "a": a_name, "b": b_name, "months": len(months),
                     "estimate": est, "ci_low": lo, "ci_high": hi, "supported": bool(lo > 0)})
    out = pd.DataFrame(rows)
    out.to_csv(dest / f"endpoints{suffix}.csv", index=False)
    print(f"{cfg['data']['category']} ({args.period}) - paired circular block bootstrap, "
          f"{bs['block_months']}-month blocks, {bs['draws']} draws")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
