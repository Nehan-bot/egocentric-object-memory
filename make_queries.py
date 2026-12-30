import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

T = "timestamp[ns]"
XYZ = ["t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]"]

# Split whole recordings: in each activity, 1st and 2nd train, 3rd validation, 4th test
recordings = list(pd.read_csv("all_gaps.csv")["recording"].unique())
split, count = {}, {}
for name in recordings:
    kind = name.split("_seq")[0]
    split[name] = ["train", "train", "val", "test"][count.get(kind, 0) % 4]
    count[kind] = count.get(kind, 0) + 1

moves = pd.read_csv("moves.csv")
key = ["recording", "object", "start_ns"]
all_moves = set(moves[key].itertuples(index=False, name=None))
by_wearer = set(moves.loc[moves["nearest_m"] <= 1.0, key].itertuples(index=False, name=None))

rows = []
for name in recordings:
    folder = Path("data") / name
    instances = json.loads((folder / "instances.json").read_text(encoding="utf-8"))
    dynamic = {v["instance_id"]: v["instance_name"] for v in instances.values()
               if v.get("motion_type") == "dynamic" and v.get("instance_type") == "object"}
    boxes = pd.read_csv(folder / "2d_bounding_box.csv",
                        usecols=["stream_id", "object_uid", T, "visibility_ratio[%]"])
    boxes = boxes[(boxes["stream_id"] == "214-1") & (boxes["visibility_ratio[%]"] > 0.1)]
    positions = pd.read_csv(folder / "scene_objects.csv", usecols=["object_uid", T] + XYZ)

    for uid, obj in dynamic.items():
        seen = np.sort(boxes.loc[boxes["object_uid"] == uid, T].unique())
        track = positions[(positions["object_uid"] == uid) & (positions[T] >= 0)].sort_values(T)
        if len(seen) == 0 or track.empty:
            continue
        times, xyz = track[T].to_numpy(), track[XYZ].to_numpy()
        at = lambda t: xyz[max(np.searchsorted(times, t, side="right") - 1, 0)]

        for start, stop in zip(seen, np.append(seen[1:], boxes[T].max())):
            gap_key = (name, obj, int(start))
            if (stop - start) / 1e9 <= 2.0 or gap_key in by_wearer:
                continue
            # Ask "where is it?" 2 s after the last sighting, then every 5 s
            for t in np.arange(start + int(2e9), stop, int(5e9)):
                error = float(np.linalg.norm(at(t) - at(start)))
                moved = error > 0.25
                if moved and gap_key not in all_moves:
                    continue  # moved and came back: we cannot tell who did it
                rows.append({"split": split[name], "recording": name, "object": obj,
                             "start_ns": int(start), "elapsed_s": (t - start) / 1e9,
                             "error_m": error, "moved": int(moved)})

queries = pd.DataFrame(rows)
queries.to_csv("queries.csv", index=False)

for part in ["train", "val"]:  # the test set stays unopened until the end
    q = queries[queries["split"] == part]
    events = q[q["moved"] == 1].drop_duplicates(key)
    print(f"\n{part}: {len(q)} queries, {q['moved'].sum()} moved, {len(events)} separate moves")
    if q["moved"].nunique() < 2:
        print("  Not enough of both classes to score")
        continue
    print(f"  Last-place-seen correct within 0.25 m: {100 * (1 - q['moved'].mean()):.1f}%")
    print(f"  Time-since-seen AUROC: {roc_auc_score(q['moved'], q['elapsed_s']):.3f}  (0.5 = guessing)")
    print(f"  Average precision: {average_precision_score(q['moved'], q['elapsed_s']):.3f}"
          f"  (guessing = {q['moved'].mean():.3f})")