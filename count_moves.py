import json
from pathlib import Path

import numpy as np
import pandas as pd

GAP_SECONDS = 2.0    # unseen for longer than this counts as "out of view"
MOVE_METRES = 0.25   # moved further than this counts as "moved"
MIN_VISIBLE = 0.1    # ignore objects that are more than 90% hidden
T = "timestamp[ns]"
XYZ = ["t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]"]

folder = next(Path("data").glob("*multiuser_meal*"))
with open(folder / "instances.json", encoding="utf-8") as f:
    instances = json.load(f)
dynamic = {v["instance_id"]: v["instance_name"] for v in instances.values()
           if v.get("motion_type") == "dynamic" and v.get("instance_type") == "object"}

# Sightings in the RGB (colour) camera only
boxes = pd.read_csv(folder / "2d_bounding_box.csv",
                    usecols=["stream_id", "object_uid", T, "visibility_ratio[%]"])
boxes = boxes[(boxes["stream_id"] == "214-1") & (boxes["visibility_ratio[%]"] > MIN_VISIBLE)]
end_time = boxes[T].max()

positions = pd.read_csv(folder / "scene_objects.csv", usecols=["object_uid", T] + XYZ)

rows = []
for uid, name in dynamic.items():
    seen = np.sort(boxes.loc[boxes["object_uid"] == uid, T].unique())
    track = positions[(positions["object_uid"] == uid) & (positions[T] >= 0)].sort_values(T)
    if len(seen) == 0 or track.empty:
        continue
    times, xyz = track[T].to_numpy(), track[XYZ].to_numpy()

    def position_at(t):
        return xyz[max(np.searchsorted(times, t, side="right") - 1, 0)]

    # Each gap runs from one sighting to the next (or to the end of the recording)
    for start, stop in zip(seen, np.append(seen[1:], end_time)):
        seconds = (stop - start) / 1e9
        if seconds > GAP_SECONDS:
            distance = float(np.linalg.norm(position_at(stop) - position_at(start)))
            rows.append({"object": name, "unseen_s": round(seconds, 1),
                         "moved_m": round(distance, 2)})

gaps = pd.DataFrame(rows, columns=["object", "unseen_s", "moved_m"])
moved = gaps[gaps["moved_m"] > MOVE_METRES]
print("Out-of-view gaps:", len(gaps))
print("Gaps where the object moved:", len(moved))
print("Different objects that moved:", moved["object"].nunique())
print(moved.sort_values("moved_m", ascending=False).head(15).to_string(index=False))
gaps.to_csv("gaps.csv", index=False)