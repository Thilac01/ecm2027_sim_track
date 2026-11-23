from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

files = sorted(Path("dataset/data").rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No parquet files found in dataset/data")

actions = np.concatenate([
    np.asarray(
        pq.read_table(f, columns=["action"])
        .column("action")
        .to_pylist(),
        dtype=np.float32
    )
    for f in files
])

gripper = actions[:, 15]   # right gripper

transitions = np.flatnonzero(np.diff(gripper) != 0) + 1

print("Transitions:", transitions.tolist())
print("Total transitions:", len(transitions))

events = []
for idx, frame in enumerate(transitions, start=1):
    time_s = frame / 30.0
    cmd = "CLOSE" if gripper[frame] < 0 else "OPEN"
    events.append({
        "event_id": idx,
        "frame": int(frame),
        "time_s": float(time_s),
        "command": cmd
    })

events_df = pd.DataFrame(events)
print("\n=== EVENTS ===")
print(events_df)

phases = []
current_close = None

for e in events:
    if e["command"] == "CLOSE":
        current_close = e
    elif e["command"] == "OPEN" and current_close is not None:
        duration_frames = e["frame"] - current_close["frame"]
        duration_s = duration_frames / 30.0

        phases.append({
            "phase_id": len(phases) + 1,
            "close_frame": current_close["frame"],
            "open_frame": e["frame"],
            "close_time_s": current_close["time_s"],
            "open_time_s": e["time_s"],
            "duration_frames": duration_frames,
            "duration_s": duration_s
        })
        current_close = None

phases_df = pd.DataFrame(phases)

print("\n=== CLOSE -> OPEN PHASES ===")
print(phases_df)

if len(phases_df) > 0:
    print("\n=== PHASE SUMMARY ===")
    print("Number of phases:", len(phases_df))
    print("Shortest phase (s):", phases_df["duration_s"].min())
    print("Longest phase (s):", phases_df["duration_s"].max())
    print("Mean phase duration (s):", phases_df["duration_s"].mean())

events_df.to_csv("gripper_events_clean.csv", index=False)
phases_df.to_csv("gripper_phases.csv", index=False)

print("\nSaved:")
print(" - gripper_events_clean.csv")
print(" - gripper_phases.csv")