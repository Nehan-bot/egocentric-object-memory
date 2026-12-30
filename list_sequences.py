import json

# Load the download links file
with open("adt_links.json", encoding="utf-8") as f:
    data = json.load(f)

# Recording names are the keys under "sequences"
names = list(data.get("sequences", data))

# Two-person recordings usually have "multi" in the name
multi = [n for n in names if "multi" in n.lower()]

print("All recordings:", len(names))
print("Two-person candidates:", len(multi))
for n in multi[:10]:
    print(n)