import json
from pathlib import Path

import numpy as np
import pandas as pd

T = "timestamp[ns]"
XYZ = ["t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]"]
REACHES = [0.75, 1.0, 1.5]  # metres; 1.0 is the main setting

recordings = pd.read_csv("all_gaps.csv")["recording"].unique()
results = []
for name in recordings:
    folder = Path("data") / name
    instances = json.loads((folder / "instances.json").read_text(encoding="utf-8"))
    dynamic = {v["instance_id"]: v["instance_name"] for v in instances.values()
               if v.get("motion_type") == "dynamic" and v.get("instance_type") == "object"}
    boxes = pd.read_csv(folder / "2d_bounding_box.csv",
                        usecols=["stream_id", "object_uid", T, "visibility_ratio[%]"])
    boxes = boxes[(boxes["stream_id"] == "214-1") & (boxes["visibility_ratio[%]"] > 0.1)]
    positions = pd.read_csv(folder / "scene_objects.csv", usecols=["object_uid", T] + XYZ)

    # Wearer's head path. Trajectory time is in microseconds, labels are in nanoseconds
    head = pd.read_csv(folder / "aria_trajectory.csv").sort_values("tracking_timestamp_us")
    head_t = head["tracking_timestamp_us"].to_numpy() * 1000

    for uid, obj in dynamic.items():
        seen = np.sort(boxes.loc[boxes["object_uid"] == uid, T].unique())
        track = positions[(positions["object_uid"] == uid) & (positions[T] >= 0)].sort_values(T)
        if len(seen) == 0 or track.empty:
            continue
        times, xyz = track[T].to_numpy(), track[XYZ].to_numpy()
        index_at = lambda t: max(np.searchsorted(times, t, side="right") - 1, 0)

        for start, stop in zip(seen, np.append(seen[1:], boxes[T].max())):
            i, j = index_at(start), index_at(stop)
            if (stop - start) / 1e9 <= 2.0 or np.linalg.norm(xyz[j] - xyz[i]) <= 0.25:
                continue
            # Find the part of the gap during which the object was travelling
            path = xyz[i:j + 1]
            left = np.argmax(np.linalg.norm(path - xyz[i], axis=1) > 0.1)
            arrived = np.nonzero(np.linalg.norm(path - xyz[j], axis=1) > 0.1)[0][-1]
            first = i + max(min(left, arrived) - 1, 0)
            last = i + min(max(left, arrived) + 1, len(path) - 1)
            move_t, move_xyz = times[first:last + 1], xyz[first:last + 1]

            nearest = np.nan  # stays empty if we have no head position for that time
            if head_t[0] <= move_t[0] and move_t[-1] <= head_t[-1]:
                head_x = np.interp(move_t, head_t, head["tx_world_device"])
                head_z = np.interp(move_t, head_t, head["tz_world_device"])
                # y points up, so floor distance uses x and z
                nearest = float(np.hypot(move_xyz[:, 0] - head_x, move_xyz[:, 2] - head_z).min())
            results.append({"recording": name, "object": obj, "start_ns": start,
                            "stop_ns": stop, "nearest_m": nearest})

moves = pd.DataFrame(results)
moves.to_csv("moves.csv", index=False)
print("Moved gaps:", len(moves))
print("No head position (check timestamps):", int(moves["nearest_m"].isna().sum()))
for reach in REACHES:
    print(f"Reach {reach} m -> someone else: {(moves['nearest_m'] > reach).sum()}, "
          f"wearer within reach: {(moves['nearest_m'] <= reach).sum()}")