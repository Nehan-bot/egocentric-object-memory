import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

q = pd.read_csv("history_queries.csv")
y = q["moved"].to_numpy()
log_time = np.log(q[["elapsed_s"]].to_numpy())
moving = q[["moving_when_seen"]].to_numpy()
earlier = np.log1p(q[["earlier_moves"]].to_numpy())
extras = {"base (category + time)": [], "+ moving when seen": [moving],
          "+ earlier moves": [earlier], "+ both": [moving, earlier]}

scores = {label: np.zeros(len(q)) for label in extras}
folds = GroupKFold(n_splits=min(5, q["recording"].nunique()))
for train_i, held_i in folds.split(q, y, q["recording"]):
    encoder = OneHotEncoder(handle_unknown="ignore").fit(q.loc[train_i, ["category"]])
    base = np.column_stack([encoder.transform(q[["category"]]).toarray(), log_time])
    for label, extra in extras.items():
        x = np.column_stack([base] + extra)
        model = LogisticRegression(C=0.1, max_iter=2000).fit(x[train_i], y[train_i])
        scores[label][held_i] = model.predict_proba(x[held_i])[:, 1]

rest = q["moving_when_seen"].to_numpy() == 0  # object was still when last seen
for title, mask in [("All queries", np.ones(len(q), bool)), ("Still when last seen", rest)]:
    print(f"\n{title}: {mask.sum()} queries, {y[mask].sum()} moved")
    for label, s in scores.items():
        print(f"  {label:24s} AUROC {roc_auc_score(y[mask], s[mask]):.3f}  "
              f"average precision {average_precision_score(y[mask], s[mask]):.3f}")

print(f"\nOne-line rule 'flag if it was moving': flags {moving.sum()} queries, "
      f"{100 * y[~rest].mean():.0f}% of flags correct, "
      f"catches {100 * y[~rest].sum() / y.sum():.0f}% of moved cases")

events = q[(q["moved"] == 1) & rest].drop_duplicates(["recording", "object", "start_ns"])
print(f"Separate moves of objects that were still when last seen: {len(events)}")
