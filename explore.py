import json
from collections import Counter
from pathlib import Path

import pandas as pd

folder = next(Path("data").glob("*multiuser_meal*"))

# Object descriptions
with open(folder / "instances.json", encoding="utf-8") as f:
    instances = json.load(f)

print("Instances:", len(instances))
print("Example:", json.dumps(next(iter(instances.values())), indent=2))
print("Motion types:", Counter(v.get("motion_type") for v in instances.values()))

# First rows of each table (nrows keeps it fast)
for name in ["scene_objects.csv", "2d_bounding_box.csv"]:
    table = pd.read_csv(folder / name, nrows=5)
    print(f"\n--- {name} ---")
    print(table.T)   # .T flips it, so every column is readable