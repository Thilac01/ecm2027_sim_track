
import json
from pathlib import Path

info_path = Path("dataset/meta/info.json")

with info_path.open(encoding="utf-8") as f:
    info = json.load(f)

print("===== CAMERA FEATURES =====")

for name, feature in info.get("features", {}).items():
    if feature.get("dtype") == "video":
        print("Camera:", name)
        print("Shape:", feature.get("shape"))
        print("Details:", feature)

print("\n===== LOCAL VIDEO FILES =====")

videos = sorted(Path("dataset/videos").rglob("*.mp4"))

if not videos:
    print("No videos downloaded yet.")
else:
    for video in videos:
        print(video, round(video.stat().st_size / 1e6, 2), "MB")
