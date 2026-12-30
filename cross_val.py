import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

q = pd.read_csv("queries.csv")
q = q[q["split"] != "test"].reset_index(drop=True)  # test stays unopened

category = {}
for name in q["recording"].unique():
    text = (Path("data") / name / "instances.json").read_text(encoding="utf-8")
    for v in json.loads(text).values():
        category[(name, v["instance_name"])] = v.get("category", "unknown")
q["category"] = [category[k] for k in zip(q["recording"], q["object"])]
log_time = np.log(q["elapsed_s"].to_numpy())
y = q["moved"].to_numpy()

# Each recording is predicted by a model that never saw it
score = np.zeros(len(q))
folds = GroupKFold(n_splits=min(5, q["recording"].nunique()))
for train_i, held_i in folds.split(q, y, q["recording"]):
    encoder = OneHotEncoder(handle_unknown="ignore").fit(q.loc[train_i, ["category"]])
    x = np.column_stack([encoder.transform(q[["category"]]).toarray(), log_time])
    model = LogisticRegression(C=0.1, max_iter=2000).fit(x[train_i], y[train_i])
    score[held_i] = model.predict_proba(x[held_i])[:, 1]

base = -q["elapsed_s"].to_numpy()
events = q[q["moved"] == 1].drop_duplicates(["recording", "object", "start_ns"])
print(f"{len(q)} queries, {y.sum()} moved, {len(events)} separate moves")
for label, s in [("Shorter time", base), ("Category + time", score)]:
    flagged = np.argsort(-s, kind="stable")[: len(y) // 10]
    print(f"{label}: AUROC {roc_auc_score(y, s):.3f}, average precision "
          f"{average_precision_score(y, s):.3f}, caught in riskiest 10% "
          f"{100 * y[flagged].sum() / y.sum():.0f}%")

rng = np.random.default_rng(0)
groups = [g.index.to_numpy() for _, g in q.groupby("recording")]
gain = []
for _ in range(1000):
    i = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
    if 0 < y[i].sum() < len(i):
        gain.append(roc_auc_score(y[i], score[i]) - roc_auc_score(y[i], base[i]))
low, high = np.percentile(gain, [2.5, 97.5])
print(f"AUROC gain, 95% range: {low:+.3f} to {high:+.3f}")