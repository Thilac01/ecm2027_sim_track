
import numpy as np
from pathlib import Path

data = np.load(
    "evaluation/robotics_aware_lstm_results.npz"
)

actions = data["predictions"].astype(np.float64).copy()
truth = data["ground_truth"].astype(np.float64)
frames = data["frame_ids"]

print("===== STEP 29: COMMAND VALIDATION =====")

# Check that input values are finite
assert np.isfinite(actions).all()

for name, start in [
    ("Left arm", 3),
    ("Right arm", 10)
]:
    q = actions[:, start:start + 4]

    norms = np.linalg.norm(q, axis=1)

    print(f"\n{name} quaternion")
    print("Before normalization:")
    print("  Minimum norm:", norms.min())
    print("  Maximum norm:", norms.max())

    if np.any(norms < 1e-8):
        raise ValueError(
            f"{name}: near-zero quaternion"
        )

    # Normalize to unit quaternion
    q = q / norms[:, None]

    # Choose continuous signs between frames.
    # q and -q represent the same rotation.
    for i in range(1, len(q)):
        if np.dot(q[i], q[i-1]) < 0:
            q[i] *= -1

    actions[:, start:start + 4] = q

    print("After normalization:")
    print("  Mean norm:",
          np.mean(np.linalg.norm(q, axis=1)))

    # Angular difference between adjacent predictions
    dots = np.abs(np.sum(q[1:] * q[:-1], axis=1))
    dots = np.clip(dots, 0.0, 1.0)

    angles = np.degrees(
        2 * np.arccos(dots)
    )

    print("  Max adjacent rotation (deg):",
          angles.max())
    print("  Mean adjacent rotation (deg):",
          angles.mean())

# Check Cartesian position changes
for name, start in [
    ("Left arm", 0),
    ("Right arm", 7)
]:
    xyz = actions[:, start:start + 3]

    distances = np.linalg.norm(
        np.diff(xyz, axis=0),
        axis=1
    )

    print(f"\n{name} position")
    print("Max sampled displacement (m):",
          distances.max())
    print("Mean sampled displacement (m):",
          distances.mean())

# Preserve valid binary gripper commands
actions[:, 14:16] = np.where(
    actions[:, 14:16] >= 0,
    1.0, -1.0
)

assert np.isfinite(actions).all()

for start in [3, 10]:
    norms = np.linalg.norm(
        actions[:, start:start + 4],
        axis=1
    )
    assert np.allclose(norms, 1.0, atol=1e-6)

Path("evaluation").mkdir(exist_ok=True)

np.savez_compressed(
    "evaluation/validated_robot_commands.npz",
    actions=actions.astype(np.float32),
    ground_truth=truth.astype(np.float32),
    frame_ids=frames
)

print("\n===== VALIDATION COMPLETE =====")
print("Saved validated_robot_commands.npz")
