
import numpy as np

stream = np.load("evaluation/offline_policy_stream.npz")
reference = np.load("evaluation/native_19d_commands.npz")

stream_actions = stream["actions"]
stream_frames = stream["frame_ids"]

ref_actions = reference["actions"]
ref_frames = reference["frame_ids"]

lookup = {
    int(frame): i
    for i, frame in enumerate(stream_frames)
}

assert all(int(f) in lookup for f in ref_frames)

matched = stream_actions[
    [lookup[int(f)] for f in ref_frames]
]

print("===== POLICY EQUIVALENCE TEST =====")
print("Matched frames:", len(matched))

# Compare non-quaternion channels
channels = list(range(0, 3))
channels += list(range(7, 10))
channels += list(range(14, 19))

difference = np.abs(
    matched[:, channels] - ref_actions[:, channels]
)

print("\nNon-quaternion maximum error:",
      difference.max())

print("Non-quaternion mean error:",
      difference.mean())

# Compare physical orientations
for name, start in [
    ("Left arm", 3),
    ("Right arm", 10)
]:
    q1 = matched[:, start:start+4].astype(np.float64)
    q2 = ref_actions[:, start:start+4].astype(np.float64)

    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
    q2 /= np.linalg.norm(q2, axis=1, keepdims=True)

    dots = np.abs(np.sum(q1 * q2, axis=1))
    dots = np.clip(dots, 0.0, 1.0)

    angle = np.degrees(
        2 * np.arccos(dots)
    )

    print(f"\n{name}")
    print("Maximum orientation difference:",
          angle.max(), "degrees")
    print("Mean orientation difference:",
          angle.mean(), "degrees")

    sign_flips = np.sum(
        np.sum(q1 * q2, axis=1) < 0
    )
    print("Equivalent opposite-sign quaternions:",
          sign_flips)

# Validation thresholds for offline numerical agreement
nonquat_ok = difference.max() < 1e-4

# Small tolerance for float32 normalization
quaternion_ok = True

for start in [3, 10]:
    q1 = matched[:, start:start+4].astype(np.float64)
    q2 = ref_actions[:, start:start+4].astype(np.float64)

    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
    q2 /= np.linalg.norm(q2, axis=1, keepdims=True)

    dots = np.abs(np.sum(q1 * q2, axis=1))
    angles = np.degrees(
        2 * np.arccos(np.clip(dots, 0, 1))
    )

    quaternion_ok &= np.max(angles) < 0.1

print("\n===== FINAL RESULT =====")

if nonquat_ok and quaternion_ok:
    print("PASS: Commands are physically equivalent")
else:
    print("FAIL: Investigate command mismatch")
