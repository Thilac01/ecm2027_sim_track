
from pathlib import Path
import numpy as np

SOURCE = Path("evaluation/validated_robot_commands.npz")
OUTPUT = Path("evaluation/native_19d_commands.npz")

data = np.load(SOURCE)

legacy = data["actions"].astype(np.float32)
frames = data["frame_ids"]

assert legacy.ndim == 2
assert legacy.shape[1] == 20
assert np.isfinite(legacy).all()

# Convert legacy 20D commands to native 19D
native = np.zeros((len(legacy), 19), dtype=np.float32)

# Arm targets and grippers remain unchanged
native[:, :16] = legacy[:, :16]

w1, w2, w3, w4 = legacy[:, 16:20].T

native[:, 16] = (w1 + w2 + w3 + w4) / 4
native[:, 17] = (-w1 + w2 + w3 - w4) / 4
native[:, 18] = (-w1 + w2 - w3 + w4) / 4

# Validate output
assert native.shape == (len(legacy), 19)
assert np.isfinite(native).all()

# Validate both quaternion sets
for start in [3, 10]:
    norms = np.linalg.norm(
        native[:, start:start + 4],
        axis=1
    )
    assert np.allclose(norms, 1.0, atol=1e-5)

# Simulator numerical protection bounds
assert np.all(np.abs(native[:, 0:3]) <= 10)
assert np.all(np.abs(native[:, 7:10]) <= 10)
assert np.all(np.abs(native[:, 16:19]) <= 10)

print("===== ECM 2027 ACTION CONVERSION =====")
print("Original shape:", legacy.shape)
print("Converted shape:", native.shape)

print("\n===== BASE VELOCITY RANGE =====")
for i, label in enumerate(["vx", "vy", "wz"]):
    values = native[:, 16 + i]
    print(
        f"{label}: "
        f"min={values.min():.5f}, "
        f"max={values.max():.5f}, "
        f"mean={values.mean():.5f}"
    )

print("\n===== FIRST CONVERTED ACTION =====")
print(native[0])

# Save metadata needed for temporal interpretation
np.savez_compressed(
    OUTPUT,
    actions=native,
    frame_ids=frames,
    source_action_dim=np.array(20),
    target_action_dim=np.array(19),
    sample_rate_hz=np.array(5.0)
)

print("\nSaved:", OUTPUT)
print("All numerical validation checks passed.")
