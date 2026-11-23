
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

files = sorted(Path("dataset/data").rglob("*.parquet"))

states_list = []
actions_list = []

for file in files:
    data = pq.read_table(
        file,
        columns=["observation.state", "action"]
    ).to_pydict()

    states_list.append(
        np.asarray(data["observation.state"], dtype=np.float32)
    )
    actions_list.append(
        np.asarray(data["action"], dtype=np.float32)
    )

states = np.concatenate(states_list)
actions = np.concatenate(actions_list)

time = np.arange(len(states)) / 30.0

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

for i in range(5):
    axes[0].plot(time, states[:, i], label=f"State {i}")

axes[0].set_title("Recorded Robot State")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("State Value")
axes[0].legend()
axes[0].grid(True)

for i in range(5):
    axes[1].plot(time, actions[:, i], label=f"Action {i}")

axes[1].set_title("Recorded Robot Actions")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Action Value")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("robot_motion.png", dpi=200)
plt.show()

print("Observation shape:", states.shape)
print("Action shape:", actions.shape)
print("Graph saved as robot_motion.png")