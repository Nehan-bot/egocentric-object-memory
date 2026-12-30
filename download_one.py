import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

# 1. Pick one two-person recording (a shared meal)
with open("adt_links.json", encoding="utf-8") as f:
    sequences = json.load(f)["sequences"]

name = sorted(n for n in sequences if "multiuser_meal" in n)[0]
info = sequences[name]["main_groundtruth"]
print("Recording:", name)
print("Download size (MB):", round(info["file_size_bytes"] / 1e6))

# 2. Download the labels into data/ (skipped if already there)
folder = Path("data") / name
folder.mkdir(parents=True, exist_ok=True)
zip_path = folder / "groundtruth.zip"
if not zip_path.exists():
    urllib.request.urlretrieve(info["download_url"], zip_path)

# 3. Check the file arrived complete
digest = hashlib.sha1(zip_path.read_bytes()).hexdigest()
if digest != info["sha1sum"]:
    zip_path.unlink()
    raise SystemExit("Download was damaged and has been removed. Run again.")

# 4. Unzip and list what is inside
with zipfile.ZipFile(zip_path) as z:
    z.extractall(folder)
for path in sorted(folder.rglob("*")):
    if path.is_file():
        print(f"{path.stat().st_size / 1e6:9.2f} MB  {path.relative_to(folder)}")