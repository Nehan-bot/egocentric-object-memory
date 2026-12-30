import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

queries = pd.read_csv("queries.csv")
queries = queries[queries["split"] != "test"].copy()  # test stays unopened

# Look up each object's category (mug, bowl, ...)
category = {}
for name in queries["recording"].unique():
    text = (Path("data") / name / "instances.json").read_text(encoding="utf-8")
    for v in json.loads(text).values():
        category[(name, v["instance_name"])] = v.get("category", "unknown")
queries["category"] = [category[k] for k in zip(queries["recording"], queries["object"])]
queries["log_time"] = np.log(queries["elapsed_s"])

train = queries[queries["split"] == "train"]
val = queries[queries["split"] == "val"].reset_index(drop=True)
encoder = OneHotEncoder(handle_unknown="ignore").fit(train[["category"]])

def features(table, use_time):
    x = encoder.transform(table[["category"]]).toarray()
    return np.column_stack([x, table["log_time"]]) if use_time else x

scores = {"Shorter time (baseline)": -val["elapsed_s"].to_numpy()}
for label, use_time in [("Category only", False), ("Category + time", True)]:
    model = LogisticRegression(C=0.1, max_iter=2000)
    model.fit(features(train, use_time), train["moved"])
    scores[label] = model.predict_proba(features(val, use_time))[:, 1]

# Resample whole recordings to see how much luck is involved
rng = np.random.default_rng(0)
groups = [g.index.to_numpy() for _, g in val.groupby("recording")]
samples = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
           for _ in range(1000)]
y = val["moved"].to_numpy()
samples = [s for s in samples if 0 < y[s].sum() < len(s)]
base = scores["Shorter time (baseline)"]

for label, score in scores.items():
    flagged = np.argsort(-score, kind="stable")[: len(y) // 10]  # riskiest 10%
    print(f"\n{label}")
    print(f"  AUROC {roc_auc_score(y, score):.3f}   average precision "
          f"{average_precision_score(y, score):.3f} (guessing {y.mean():.3f})")
    print(f"  Moved cases caught by flagging the riskiest 10%: {100 * y[flagged].sum() / y.sum():.0f}%")
    if label != "Shorter time (baseline)":
        gain = [roc_auc_score(y[s], score[s]) - roc_auc_score(y[s], base[s]) for s in samples]
        low, high = np.percentile(gain, [2.5, 97.5])
        print(f"  AUROC gain over baseline, 95% range: {low:+.3f} to {high:+.3f}")

rates = train.groupby("category")["moved"].agg(["mean", "sum", "count"])
print("\nMost often moved categories (train):")
print(rates.sort_values("mean", ascending=False).head(6))