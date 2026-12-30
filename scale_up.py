import hashlib, json, re, urllib.request, zipfile,time
from pathlib import Path
import numpy as np
import pandas as pd

KINDS = ["multiuser_clean", "multiuser_cook", "multiuser_meal",
         "multiuser_party", "multiskeleton_party"]
NEEDED = ["instances.json", "2d_bounding_box.csv", "scene_objects.csv",
          "aria_trajectory.csv"]
T = "timestamp[ns]"
XYZ = ["t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]"]

with open("adt_links.json", encoding="utf-8") as f:
    sequences = json.load(f)["sequences"]

def fetch(name):
    folder = Path("data") / name
    if all((folder / n).exists() for n in NEEDED):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    info, zip_path = sequences[name]["main_groundtruth"], folder / "gt.zip"
    for attempt in range(1, 6):
        try:
            urllib.request.urlretrieve(info["download_url"], zip_path)
            break
        except OSError as error:  # covers dropped connections
            print(f"  attempt {attempt} failed: {error}")
            time.sleep(10)
    else:
        raise SystemExit(f"Could not download {name}. Check the internet and run again.")
    if hashlib.sha1(zip_path.read_bytes()).hexdigest() != info["sha1sum"]:
        zip_path.unlink()
        raise SystemExit(f"Damaged download for {name}. Run again.")
    with zipfile.ZipFile(zip_path) as z:
        for n in NEEDED:
            z.extract(n, folder)
    zip_path.unlink()
    return folder

def find_gaps(folder):
    instances = json.loads((folder / "instances.json").read_text(encoding="utf-8"))
    dynamic = {v["instance_id"]: v["instance_name"] for v in instances.values()
               if v.get("motion_type") == "dynamic" and v.get("instance_type") == "object"}
    boxes = pd.read_csv(folder / "2d_bounding_box.csv",
                        usecols=["stream_id", "object_uid", T, "visibility_ratio[%]"])
    boxes = boxes[(boxes["stream_id"] == "214-1") & (boxes["visibility_ratio[%]"] > 0.1)]
    positions = pd.read_csv(folder / "scene_objects.csv", usecols=["object_uid", T] + XYZ)
    rows = []
    for uid, obj in dynamic.items():
        seen = np.sort(boxes.loc[boxes["object_uid"] == uid, T].unique())
        track = positions[(positions["object_uid"] == uid) & (positions[T] >= 0)].sort_values(T)
        if len(seen) == 0 or track.empty:
            continue
        times, xyz = track[T].to_numpy(), track[XYZ].to_numpy()
        at = lambda t: xyz[max(np.searchsorted(times, t, side="right") - 1, 0)]
        for start, stop in zip(seen, np.append(seen[1:], boxes[T].max())):
            if (stop - start) / 1e9 > 2.0:
                rows.append({"recording": folder.name, "object": obj,
                             "unseen_s": (stop - start) / 1e9,
                             "moved_m": float(np.linalg.norm(at(stop) - at(start)))})
    return rows

chosen = []
for kind in KINDS:
    names = [n for n in sequences if kind in n and n.endswith("M1292")]
    names.sort(key=lambda n: int(re.search(r"seq(\d+)", n).group(1)))
    chosen += names

rows = []
for i, name in enumerate(chosen, 1):
    new = find_gaps(fetch(name))
    rows += new
    print(f"{i}/{len(chosen)} {name}: {sum(r['moved_m'] > 0.25 for r in new)} moved of {len(new)}")

gaps = pd.DataFrame(rows)
gaps.to_csv("all_gaps.csv", index=False)
moved = gaps[gaps["moved_m"] > 0.25]
print(f"\nTotal gaps: {len(gaps)}, moved: {len(moved)} ({100 * len(moved) / len(gaps):.1f}%)")
print(moved["object"].value_counts().head(10))