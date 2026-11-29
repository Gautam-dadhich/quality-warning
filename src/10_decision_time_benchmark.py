"""Step 10 - headline model comparison rerun on identical decision-time features.

Every method uses the same decision-time cohort (src/04_features.py --decision-queue
--with-text) and the same inputs, with the snapshot helpful-vote feature removed.
Models are fitted on labelled training windows and tuned on validation AP, exactly
as in the original benchmark; the test period is scored once.

For each method it reports
  * average precision (AP) on observable test windows, with a 95% month-bootstrap CI
  * the 50-slot queue over ALL eligible test windows: confirmed spikes, observable
    non-events, unknown outcomes, verified yield (all slots) and observable precision

Outputs (results_dir): decision_time_benchmark.csv, decision_time_paired.csv

    python src/10_decision_time_benchmark.py
"""
import argparse
from importlib import import_module

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from utils import load_config, load_table, resolve

models = import_module("06_models")
queue = import_module("08_decision_queue")
KEY = ["decision_date", "product_id"]


def month_boot(y, scores_list, month, n_boot, seed):
    """Bootstrap AP over resampled months; returns array (n_boot, n_scores)."""
    rng = np.random.default_rng(seed)
    groups = {m: np.where(month == m)[0] for m in np.unique(month)}
    months = np.array(list(groups))
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[m] for m in rng.choice(months, len(months), replace=True)])
        if 0 < y[idx].sum() < len(idx):
            out.append([average_precision_score(y[idx], s[idx]) for s in scores_list])
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    cfg = load_config(parser.parse_args().config)
    seed, mcfg = cfg["seed"], cfg["models"]
    df = load_table(cfg["features"]["features_table"] + "_queue", parse_dates=["decision_date"])
    try:
        docs = load_table(cfg["features"]["docs_table"] + "_queue", parse_dates=["decision_date"])
        df = df.merge(docs, on=KEY, how="left", validate="one_to_one")
        df["doc"] = df["doc"].fillna("").astype(str)
        has_text = True
    except FileNotFoundError:
        print("No queue documents found: run 04_features.py --decision-queue --with-text for the +T models.")
        has_text = False

    tr = (df.split.eq("train") & df.label.notna()).to_numpy()
    va = (df.split.eq("val") & df.label.notna()).to_numpy()
    te = df.split.eq("test").to_numpy()
    y = df["label"].fillna(-1).astype(int).to_numpy()
    structured, aspects, cusum = queue.decision_features(df, cfg)
    assert "helpful_mean_past" not in structured + aspects
    sets = {"S": structured, "S+A": structured + aspects}

    scores = pd.DataFrame(index=df.index)
    val_ap = {}

    def pick(name, candidates):
        """candidates: list of (label, full score vector). Keep the best on validation AP."""
        best = max(candidates, key=lambda c: average_precision_score(y[va], c[1][va]))
        scores[name] = best[1]
        val_ap[name] = average_precision_score(y[va], best[1][va])
        print(f"  {name:<28s} val AP {val_ap[name]:.4f}  ({best[0]})")

    pick("High low-rating share", [("", df["low_share_past"].to_numpy())])
    pick("Rising low-rating share", [("", df["low_share_change"].to_numpy())])
    pick("CUSUM", [(c, df[c].to_numpy()) for c in cusum])

    if has_text:
        t = mcfg["tfidf"]
        tfidf = TfidfVectorizer(max_features=t["max_features"], ngram_range=tuple(t["ngram_range"]),
                                min_df=t["min_df"], sublinear_tf=True, stop_words="english", dtype=np.float32)
        tfidf.fit(df.loc[tr, "doc"])
        T = tfidf.transform(df["doc"])
        svd = TruncatedSVD(n_components=min(mcfg["svd_components"], T.shape[1] - 1), random_state=seed)
        svd.fit(T[tr])
        T_svd = svd.transform(T)

    for fs in ["S", "S+A"] + (["S+A+T"] if has_text else []):
        num = models.numeric_matrix(df, sets.get(fs, sets["S+A"]))
        sc = StandardScaler().fit(num[tr])
        Xlr = sc.transform(num)
        Xgb = num
        if fs == "S+A+T":
            Xlr = sparse.hstack([sparse.csr_matrix(Xlr), T]).tocsr()
            Xgb = np.hstack([num, T_svd])
        cands = []
        for C in mcfg["logreg_C"]:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
            cands.append((f"C={C}", m.fit(Xlr[tr], y[tr]).predict_proba(Xlr)[:, 1]))
        pick(f"Logistic, {fs}", cands)
        cands = []
        for params in mcfg["hgb_grid"]:
            m = HistGradientBoostingClassifier(**params, l2_regularization=1.0, early_stopping=False,
                                               random_state=seed)
            cands.append((f"leaves={params['max_leaf_nodes']}", m.fit(Xgb[tr], y[tr]).predict_proba(Xgb)[:, 1]))
        pick(f"Boosting, {fs}", cands)
        if fs == "S+A":
            # coverage-adjusted policy, for reference (same as src/08_decision_queue.py)
            all_train = df.split.eq("train").to_numpy()
            best_leaves = max(zip(mcfg["hgb_grid"], cands),
                              key=lambda pc: average_precision_score(y[va], pc[1][1][va]))[0]
            cov = HistGradientBoostingClassifier(**best_leaves, l2_regularization=1.0, early_stopping=False,
                                                 random_state=seed)
            cov.fit(Xgb[all_train], df.loc[all_train, "label"].notna().astype(int))
            scores["Coverage-adjusted (boosting S+A)"] = scores["Boosting, S+A"] * cov.predict_proba(Xgb)[:, 1]
            val_ap["Coverage-adjusted (boosting S+A)"] = np.nan

    # ---------------- evaluation on the test period
    obs = te & (y >= 0)
    month = df.loc[obs, "decision_date"].to_numpy()
    cols = list(scores.columns)
    boot = month_boot(y[obs], [scores.loc[obs, c].to_numpy() for c in cols], month,
                      cfg["evaluation"]["n_bootstrap"], seed)
    outcomes = df.loc[te, KEY + ["label"]]
    rows = []
    for j, c in enumerate(cols):
        ap = average_precision_score(y[obs], scores.loc[obs, c])
        q = queue.evaluate_queue(df.loc[te, KEY].assign(s=scores.loc[te, c].to_numpy()), outcomes, "s", 50)
        k = q.outcome.value_counts()
        ev_, ne, un = k.get("event", 0), k.get("non_event", 0), k.get("unknown", 0)
        rows.append({"method": c, "val_ap": val_ap.get(c), "test_ap": ap,
                     "ci_low": np.percentile(boot[:, j], 2.5), "ci_high": np.percentile(boot[:, j], 97.5),
                     "test_prevalence": y[obs].mean(), "queue50_confirmed": ev_, "queue50_non_event": ne,
                     "queue50_unknown": un, "verified_yield": ev_ / len(q),
                     "observable_precision": ev_ / max(ev_ + ne, 1)})
    res = pd.DataFrame(rows)

    # paired AP differences (same resampled months)
    def paired(a, b):
        ia, ib = cols.index(a), cols.index(b)
        d = boot[:, ia] - boot[:, ib]
        obs_d = res.loc[ia, "test_ap"] - res.loc[ib, "test_ap"]
        return {"a": a, "b": b, "delta_ap": obs_d, "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)}
    ml = [c for c in cols if c.startswith(("Logistic", "Boosting"))]
    best = max(ml, key=lambda c: val_ap[c])
    pairs = [paired(best, "CUSUM"), paired("Boosting, S+A", "Boosting, S"), paired("Logistic, S+A", "Logistic, S")]
    if has_text:
        pairs += [paired("Boosting, S+A+T", "Boosting, S"), paired("Logistic, S+A+T", "Logistic, S")]
    pairs = pd.DataFrame(pairs)

    dest = resolve(cfg.get("results_dir", "results"))
    res.to_csv(dest / "decision_time_benchmark.csv", index=False)
    pairs.to_csv(dest / "decision_time_paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\nValidation-selected model: {best}")
    print(res.round(4).to_string(index=False))
    print("\nPaired AP differences:\n", pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
