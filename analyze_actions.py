
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

files = sorted(Path("dataset/data").rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found in dataset/data")

print(f"Found {len(files)} Parquet files")

for file in files:
    print("\nReading:", file)

    table = pq.read_table(file)
    print("Rows:", table.num_rows)
    print("Columns:", table.column_names)

    data = table.to_pydict()

    if "action" not in data:
        continue

    actions = np.asarray(data["action"], dtype=np.float32)

    print("\nAction array shape:", actions.shape)
    print("\nFirst recorded action:")
    print(actions[0])

    print("\nPer-action statistics:")
    print("Index | Minimum | Maximum | Mean")

    for i in range(actions.shape[1]):
        values = actions[:, i]
        print(
            f"{i:5d} | "
            f"{values.min():8.3f} | "
            f"{values.max():8.3f} | "
            f"{values.mean():8.3f}"
        )

    if "observation.state" in data:
        states = np.asarray(
            data["observation.state"], dtype=np.float32
        )
        print("\nObservation array shape:", states.shape)
        print("First 10 observation values:")
        print(states[0, :10])