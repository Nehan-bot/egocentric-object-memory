import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

q = pd.read_csv("queries.csv")
category = {}
for name in q["recording"].unique():
    text = (Path("data") / name / "instances.json").read_text(encoding="utf-8")
    for v in json.loads(text).values():
        category[(name, v["instance_name"])] = v.get("category", "unknown")
q["category"] = [category[k] for k in zip(q["recording"], q["object"])]

train = q[q["split"] != "test"]
test = q[q["split"] == "test"].reset_index(drop=True)
encoder = OneHotEncoder(handle_unknown="ignore").fit(train[["category"]])

def features(t):
    return np.column_stack([encoder.transform(t[["category"]]).toarray(),
                            np.log(t["elapsed_s"])])

model = LogisticRegression(C=0.1, max_iter=2000).fit(features(train), train["moved"])
score = model.predict_proba(features(test))[:, 1]
base = -test["elapsed_s"].to_numpy()
y = test["moved"].to_numpy()

events = test[test["moved"] == 1].drop_duplicates(["recording", "object", "start_ns"])
lines = [f"Test: {len(test)} queries, {y.sum()} moved, {len(events)} separate moves"]
for label, s in [("Shorter time", base), ("Category + time", score)]:
    flagged = np.argsort(-s, kind="stable")[: len(y) // 10]
    lines.append(f"{label}: AUROC {roc_auc_score(y, s):.3f}, average precision "
                 f"{average_precision_score(y, s):.3f}, caught in riskiest 10% "
                 f"{100 * y[flagged].sum() / y.sum():.0f}%")

rng = np.random.default_rng(0)
groups = [g.index.to_numpy() for _, g in test.groupby("recording")]
gain = []
for _ in range(1000):
    i = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
    if 0 < y[i].sum() < len(i):
        gain.append(roc_auc_score(y[i], score[i]) - roc_auc_score(y[i], base[i]))
low, high = np.percentile(gain, [2.5, 97.5])
lines.append(f"AUROC gain, 95% range: {low:+.3f} to {high:+.3f}")

report = "\n".join(lines)
print(report)
Path("test_results.txt").write_text(report + "\n", encoding="utf-8")