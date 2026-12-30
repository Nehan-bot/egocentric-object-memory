import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

T = "timestamp[ns]"
XYZ = ["t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]"]
q = pd.read_csv("queries.csv")
q = q[q["split"] != "test"].reset_index(drop=True)
q["moving_when_seen"], q["earlier_moves"], q["category"] = 0, 0, "unknown"

for name, part in q.groupby("recording"):
    folder = Path("data") / name
    instances = json.loads((folder / "instances.json").read_text(encoding="utf-8"))
    info = {v["instance_name"]: (v["instance_id"], v.get("category", "unknown"))
            for v in instances.values() if v.get("instance_type", "object") == "object"}
    boxes = pd.read_csv(folder / "2d_bounding_box.csv",
                        usecols=["stream_id", "object_uid", T, "visibility_ratio[%]"])
    boxes = boxes[(boxes["stream_id"] == "214-1") & (boxes["visibility_ratio[%]"] > 0.1)]
    positions = pd.read_csv(folder / "scene_objects.csv", usecols=["object_uid", T] + XYZ)

    for obj, rows in part.groupby("object"):
        uid, cat = info[obj]
        q.loc[rows.index, "category"] = cat
        seen = np.sort(boxes.loc[boxes["object_uid"] == uid, T].unique())
        track = positions[(positions["object_uid"] == uid) & (positions[T] >= 0)].sort_values(T)
        times, xyz = track[T].to_numpy(), track[XYZ].to_numpy()
        # Positions ONLY at moments the wearer could see the object
        where = xyz[np.maximum(np.searchsorted(times, seen, side="right") - 1, 0)]
        jumped = np.r_[False, np.linalg.norm(np.diff(where, axis=0), axis=1) > 0.25]
        total_jumps = np.cumsum(jumped)

        for start, group in rows.groupby("start_ns"):
            i = np.searchsorted(seen, start, side="right") - 1  # last sighting
            recent = where[np.searchsorted(seen, start - int(3e9)): i + 1]
            moving = np.linalg.norm(recent - where[i], axis=1).max() > 0.1
            q.loc[group.index, "moving_when_seen"] = int(moving)
            q.loc[group.index, "earlier_moves"] = int(total_jumps[i])

y = q["moved"].to_numpy()
base_x = np.log(q[["elapsed_s"]].to_numpy())
history_x = np.column_stack([q["moving_when_seen"], np.log1p(q["earlier_moves"])])
scores = {"Category + time": np.zeros(len(q)), "Category + time + history": np.zeros(len(q))}
folds = GroupKFold(n_splits=min(5, q["recording"].nunique()))
for train_i, held_i in folds.split(q, y, q["recording"]):
    encoder = OneHotEncoder(handle_unknown="ignore").fit(q.loc[train_i, ["category"]])
    old = np.column_stack([encoder.transform(q[["category"]]).toarray(), base_x])
    for label, x in zip(scores, [old, np.column_stack([old, history_x])]):
        model = LogisticRegression(C=0.1, max_iter=2000).fit(x[train_i], y[train_i])
        scores[label][held_i] = model.predict_proba(x[held_i])[:, 1]

for label, s in scores.items():
    flagged = np.argsort(-s, kind="stable")[: len(y) // 10]
    print(f"{label}: AUROC {roc_auc_score(y, s):.3f}, average precision "
          f"{average_precision_score(y, s):.3f}, caught in riskiest 10% "
          f"{100 * y[flagged].sum() / y.sum():.0f}%")
print(q.groupby("moving_when_seen")["moved"].agg(["mean", "sum", "count"]))

old, new = scores.values()
rng = np.random.default_rng(0)
groups = [g.index.to_numpy() for _, g in q.groupby("recording")]
gain = []
for _ in range(1000):
    i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
    if 0 < y[i].sum() < len(i):
        gain.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
low, high = np.percentile(gain, [2.5, 97.5])
print(f"AUROC gain from history, 95% range: {low:+.3f} to {high:+.3f}")
q.to_csv("history_queries.csv", index=False)