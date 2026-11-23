
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

files = sorted(Path("dataset/data").rglob("*.parquet"))

states = np.concatenate([
    np.asarray(
        pq.read_table(
            file, columns=["observation.state"]
        ).column("observation.state").to_pylist(),
        dtype=np.float32
    )
    for file in files
])

# Measure variation in each observation channel
std = np.std(states, axis=0)
movement = np.ptp(states, axis=0)

print("===== STATE VARIATION =====")
print("Index | Std Dev | Range")

for i in range(states.shape[1]):
    print(f"{i:5d} | {std[i]:8.4f} | {movement[i]:8.4f}")

# Find the 10 most variable channels
top = np.argsort(std)[-10:][::-1]

print("\nMost variable state indices:")
print(top)

# Plot all 77 state variations
plt.figure(figsize=(14, 5))
plt.bar(np.arange(77), std)
plt.xlabel("Observation dimension")
plt.ylabel("Standard deviation")
plt.title("ECM 2027 — Variation Across Robot State Channels")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("state_variation.png", dpi=200)
plt.show()

# Plot the 10 most variable state channels
time = np.arange(len(states)) / 30.0

plt.figure(figsize=(14, 6))

for i in top:
    plt.plot(time, states[:, i], label=f"State {i}")

plt.xlabel("Time (seconds)")
plt.ylabel("Recorded value")
plt.title("Top 10 Most Variable Robot State Channels")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("active_robot_states.png", dpi=200)
plt.show()