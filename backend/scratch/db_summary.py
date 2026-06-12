import json

json_path = "../data/raw/Lider Patronlar birliği Online Toplantı-Prestij Reklam.json"
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

raw_segs = data.get("segments", data.get("result", []))

print("JSON SEGMENTS INDEX 240 TO 260:")
for i in range(240, 260):
    if i < len(raw_segs):
        s = raw_segs[i]
        print(f"Index {i} - Start: {s['start']}, End: {s['end']}, Speaker: {s.get('speaker')}, Text: {s.get('text')}")
