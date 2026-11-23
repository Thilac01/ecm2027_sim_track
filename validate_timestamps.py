
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

files = sorted(Path("dataset/data").rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found")

tables = [
    pq.read_table(
        f,
        columns=["timestamp", "frame_index", "episode_index", "action"]
    )
    for f in files
]

timestamps = np.concatenate([
    np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
    for t in tables
])

frames = np.concatenate([
    np.asarray(t["frame_index"].to_pylist(), dtype=np.int64)
    for t in tables
])

episodes = np.concatenate([
    np.asarray(t["episode_index"].to_pylist(), dtype=np.int64)
    for t in tables
])

actions = np.concatenate([
    np.asarray(t["action"].to_pylist(), dtype=np.float32)
    for t in tables
])

print("===== TIMESTAMP VALIDATION =====")
print("Number of samples:", len(timestamps))
print("First timestamp:", timestamps[0])
print("Last timestamp:", timestamps[-1])
print("Duration:", timestamps[-1] - timestamps[0])

dt = np.diff(timestamps)

print("\n===== TIME INTERVALS =====")
print("Minimum dt:", dt.min())
print("Maximum dt:", dt.max())
print("Mean dt:", dt.mean())
print("Median dt:", np.median(dt))

print("\n===== VALIDATION =====")
print("All timestamps finite:", np.isfinite(timestamps).all())
print("Timestamps strictly increasing:", np.all(dt > 0))
print("Expected dt at 30 FPS:", 1 / 30)
print("Frame indices sequential:", np.all(np.diff(frames) == 1))
print("First frame index:", frames[0])
print("Last frame index:", frames[-1])
print("Unique episodes:", np.unique(episodes))

expected = timestamps[0] + np.arange(
    len(timestamps)
) / 30.0

error = timestamps - expected

print("\n===== NOMINAL VIDEO TIMELINE CHECK =====")
print("Maximum absolute offset (seconds):",
      np.max(np.abs(error)))
print("Final offset (seconds):", error[-1])

print("\n===== ACTION VALIDATION =====")
print("Action shape:", actions.shape)
print("All actions finite:", np.isfinite(actions).all())

print("\nValidation finished.")
