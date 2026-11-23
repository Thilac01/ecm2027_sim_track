
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

files = sorted(Path("dataset/data").rglob("*.parquet"))

actions = np.concatenate([
    np.asarray(
        pq.read_table(f, columns=["action"])
        .column("action")
        .to_pylist(),
        dtype=np.float64
    )
    for f in files
])

print("===== ACTION CHANNEL STATISTICS =====")
print(f"{'Index':>5} {'Min':>10} {'Max':>10} "
      f"{'Std':>10} {'Unique':>10}")

for i in range(actions.shape[1]):
    x = actions[:, i]
    unique = len(np.unique(np.round(x, 5)))
    print(
        f"{i:5d} {x.min():10.4f} {x.max():10.4f} "
        f"{x.std():10.4f} {unique:10d}"
    )

print("\n===== LOW-UNIQUE CHANNELS =====")
for i in range(actions.shape[1]):
    values, counts = np.unique(
        np.round(actions[:, i], 3),
        return_counts=True
    )
    if len(values) <= 10:
        print(f"Channel {i}:")
        print(list(zip(values.tolist(), counts.tolist())))

print("\n===== ACTION CHANGES =====")
for i in range(actions.shape[1]):
    changes = np.abs(np.diff(actions[:, i]))
    print(
        f"Action {i:2d}: "
        f"max jump={changes.max():.4f}, "
        f"jumps > 0.5={np.sum(changes > 0.5)}"
    )
