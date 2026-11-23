
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

files = sorted(Path("dataset/data").rglob("*.parquet"))

states = []
actions = []

for file in files:
    data = pq.read_table(
        file,
        columns=["observation.state", "action"]
    ).to_pydict()

    states.append(np.asarray(
        data["observation.state"], dtype=np.float64
    ))
    actions.append(np.asarray(
        data["action"], dtype=np.float64
    ))

states = np.concatenate(states)
actions = np.concatenate(actions)

print("===== DATASET DIAGNOSTICS =====")
print("State shape:", states.shape)
print("Action shape:", actions.shape)

print("\n===== STATE CHANGES =====")

state_range = np.ptp(states, axis=0)
action_range = np.ptp(actions, axis=0)

print("Maximum state range:", state_range.max())
print("Median state range:", np.median(state_range))
print("State dimensions with range > 0.01:",
      np.sum(state_range > 0.01))
print("State dimensions with range > 0.001:",
      np.sum(state_range > 0.001))

print("\n===== ACTION CHANGES =====")

print("Maximum action range:", action_range.max())
print("Action dimensions with range > 0.01:",
      np.sum(action_range > 0.01))

print("\n===== FRAME-TO-FRAME DIFFERENCES =====")

state_diff = np.linalg.norm(np.diff(states, axis=0), axis=1)
action_diff = np.linalg.norm(np.diff(actions, axis=0), axis=1)

print("Median state change:", np.median(state_diff))
print("Maximum state change:", np.max(state_diff))
print("Median action change:", np.median(action_diff))
print("Maximum action change:", np.max(action_diff))

print("\n===== SAMPLE COMPARISON =====")

for frame in [0, 1000, 3000, 6000, 9000, 12000]:
    print(f"\nFrame {frame}")
    print("State first 5:", states[frame, :5])
    print("Action first 5:", actions[frame, :5])

print("\n===== FINITE VALUE CHECK =====")
print("States finite:", np.isfinite(states).all())
print("Actions finite:", np.isfinite(actions).all())
