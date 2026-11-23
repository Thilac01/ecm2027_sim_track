
from pathlib import Path
import numpy as np

SOURCE = Path(
    "evaluation/offline_policy_stream.npz"
)

data = np.load(SOURCE)
actions = np.asarray(data["actions"], dtype=np.float64)

# Offline sequence was sampled at 5 Hz.
DT = 1.0 / 5.0

assert actions.ndim == 2
assert actions.shape[1] == 19
assert np.isfinite(actions).all()

print("===== ECM 2027 COMMAND SAFETY AUDIT =====")
print("Commands:", len(actions))
print("Action dimensions:", actions.shape[1])

# Measure command position changes.
for name, start in [
    ("Left arm", 0),
    ("Right arm", 7)
]:
    positions = actions[:, start:start+3]

    displacement = np.linalg.norm(
        np.diff(positions, axis=0),
        axis=1
    )

    speed = displacement / DT

    print(f"\n{name}")
    print("Max commanded position change:",
          displacement.max(), "m")
    print("Max target-position change rate:",
          speed.max(), "m/s")

# Validate orientation and inspect changes.
for name, start in [
    ("Left arm", 3),
    ("Right arm", 10)
]:
    q = actions[:, start:start+4]

    norm = np.linalg.norm(q, axis=1)

    if np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion")

    q = q / norm[:, None]

    dots = np.abs(np.sum(q[1:] * q[:-1], axis=1))
    angles = 2 * np.arccos(
        np.clip(dots, 0, 1)
    )

    angular_rate = np.degrees(angles / DT)

    print(f"\n{name} orientation")
    print("Maximum quaternion norm error:",
          np.max(np.abs(norm - 1)))
    print("Maximum target angular change rate:",
          angular_rate.max(), "deg/s")

# Inspect base commands.
base = actions[:, 16:19]

print("\n===== BASE COMMANDS =====")
print("Max |vx|:", np.max(np.abs(base[:, 0])))
print("Max |vy|:", np.max(np.abs(base[:, 1])))
print("Max |wz|:", np.max(np.abs(base[:, 2])))

print("\n===== GRIPPER COMMANDS =====")
for index in [14, 15]:
    print(
        f"Channel {index}:",
        np.unique(actions[:, index])
    )

# Model performance limitations.
print("\n===== REQUIRED BEFORE LIVE EXECUTION =====")
print("[ ] Confirm official arm workspace limits")
print("[ ] Confirm base velocity limits")
print("[ ] Confirm actual initial end-effector poses")
print("[ ] Implement collision and reachability checks")
print("[ ] Verify control latency")
print("[ ] Validate episode reset behavior")
print("[ ] Test with the official local evaluator")

print("\nAUDIT COMPLETE")
print("No live actions were executed.")
