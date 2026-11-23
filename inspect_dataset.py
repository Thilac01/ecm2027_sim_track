
import json
from pathlib import Path

path = Path("dataset/meta/info.json")

with path.open(encoding="utf-8") as f:
    info = json.load(f)

print("\n===== ECM 2027 DATASET =====")

for key in ["robot_type", "fps", "total_episodes", "total_frames"]:
    print(f"{key}: {info.get(key, 'N/A')}")

print("\n===== OBSERVATIONS AND ACTIONS =====")

for name, feature in info.get("features", {}).items():
    print(f"{name}")
    print(f"  shape: {feature.get('shape')}")
    print(f"  dtype: {feature.get('dtype')}")
