import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

q = pd.read_csv("queries.csv")
q = q[q["split"] != "test"].reset_index(drop=True)
category = {}
for name in q["recording"].unique():
    text = (Path("data") / name / "instances.json").read_text(encoding="utf-8")
    for v in json.loads(text).values():
        category[(name, v["instance_name"])] = v.get("category", "unknown")
q["category"] = [category[k] for k in zip(q["recording"], q["object"])]

def fit_weibull(train):
    """How long does an object of each category stay where it was last seen?"""
    rows = []
    for _, g in train.groupby(["recording", "object", "start_ns"]):
        moved = g[g["moved"] == 1]
        rows.append({"category": g["category"].iloc[0], "event": int(len(moved) > 0),
                     # time of the move, or how long we watched without one
                     "t": moved["elapsed_s"].min() if len(moved) else g["elapsed_s"].max()})
    gaps = pd.DataFrame(rows)
    t, d = gaps["t"].to_numpy(), gaps["event"].sum()

    def likelihood(k):  # shared shape k
        return d * np.log(k) + (k - 1) * np.log(t[gaps["event"] == 1]).sum() \
            - d * np.log((t ** k).sum() / d) - d

    k = max(np.arange(0.1, 3.01, 0.05), key=likelihood)
    overall = (t ** k).sum() / d
    gaps["tk"] = t ** k
    sums = gaps.groupby("category")[["event", "tk"]].sum()
    # Rare categories are pulled towards the overall rate
    rates = (sums["event"] + 1) / (sums["tk"] + overall)
    return k, rates, 1 / overall

y = q["moved"].to_numpy()
ours, weibull = np.zeros(len(q)), np.zeros(len(q))
folds = GroupKFold(n_splits=min(5, q["recording"].nunique()))
for train_i, held_i in folds.split(q, y, q["recording"]):
    train, held = q.loc[train_i], q.loc[held_i]
    k, rates, default = fit_weibull(train)
    rate = held["category"].map(rates).fillna(default).to_numpy()
    weibull[held_i] = 1 - np.exp(-rate * held["elapsed_s"].to_numpy() ** k)

    encoder = OneHotEncoder(handle_unknown="ignore").fit(train[["category"]])
    x = lambda f: np.column_stack([encoder.transform(f[["category"]]).toarray(),
                                   np.log(f["elapsed_s"])])
    model = LogisticRegression(C=0.1, max_iter=2000).fit(x(train), train["moved"])
    ours[held_i] = model.predict_proba(x(held))[:, 1]
    print(f"fold shape k = {k:.2f}")

for label, s in [("Persistence filter (Weibull prior)", weibull), ("Our model", ours)]:
    flagged = np.argsort(-s, kind="stable")[: len(y) // 10]
    print(f"{label}: AUROC {roc_auc_score(y, s):.3f}, average precision "
          f"{average_precision_score(y, s):.3f}, caught in riskiest 10% "
          f"{100 * y[flagged].sum() / y.sum():.0f}%")

rng = np.random.default_rng(0)
groups = [g.index.to_numpy() for _, g in q.groupby("recording")]
gain = []
for _ in range(1000):
    i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
    if 0 < y[i].sum() < len(i):
        gain.append(roc_auc_score(y[i], ours[i]) - roc_auc_score(y[i], weibull[i]))
low, high = np.percentile(gain, [2.5, 97.5])
print(f"Our model minus persistence filter, AUROC 95% range: {low:+.3f} to {high:+.3f}")