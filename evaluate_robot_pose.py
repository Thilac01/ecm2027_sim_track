
from pathlib import Path
import numpy as np

root = Path("evaluation")

files = {
    "Single CNN": root / "evaluation_results.npz",
    "CNN + LSTM": root / "lstm_results.npz",
    "Three-camera CNN": root / "multicamera_cnn_results.npz",
}

original = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

frames = original["frame_ids"]
actions = original["actions"]

frame_map = {
    int(f): i for i, f in enumerate(frames)
}

results = {
    name: np.load(path)
    for name, path in files.items()
}

# Common evaluation frames
common = sorted(set.intersection(*[
    set(r["frame_ids"].tolist())
    for r in results.values()
]))

if not common:
    raise RuntimeError("No common test frames")

truth = actions[
    [frame_map[int(f)] for f in common]
]

def position_error(pred, gt, start):
    delta = pred[:, start:start+3] - gt[:, start:start+3]
    return np.linalg.norm(delta, axis=1)

def orientation_error(pred, gt, start):
    qp = pred[:, start:start+4].astype(np.float64)
    qg = gt[:, start:start+4].astype(np.float64)

    pn = np.linalg.norm(qp, axis=1)
    gn = np.linalg.norm(qg, axis=1)

    if np.any(pn < 1e-8) or np.any(gn < 1e-8):
        raise ValueError("Near-zero quaternion encountered")

    qp = qp / pn[:, None]
    qg = qg / gn[:, None]

    # Absolute dot product handles q and -q equivalence
    dots = np.abs(np.sum(qp * qg, axis=1))
    dots = np.clip(dots, 0.0, 1.0)

    return np.degrees(2.0 * np.arccos(dots))

print("===== ROBOT POSE EVALUATION =====")
print("Common frames:", len(common))

for name, result in results.items():
    ids = {
        int(f): i
        for i, f in enumerate(result["frame_ids"])
    }

    pred = result["predictions"][
        [ids[int(f)] for f in common]
    ]

    left_pos = position_error(pred, truth, 0)
    right_pos = position_error(pred, truth, 7)

    left_rot = orientation_error(pred, truth, 3)
    right_rot = orientation_error(pred, truth, 10)

    gt_grippers = truth[:, 14:16] >= 0
    pr_grippers = pred[:, 14:16] >= 0

    gripper_accuracy = np.mean(
        gt_grippers == pr_grippers
    ) * 100

    base_mae = np.mean(
        np.abs(pred[:, 16:20] - truth[:, 16:20])
    )

    print(f"\n{name}")
    print(f"Left position error:  {left_pos.mean():.4f} m")
    print(f"Right position error: {right_pos.mean():.4f} m")
    print(f"Left orientation error:  {left_rot.mean():.2f} deg")
    print(f"Right orientation error: {right_rot.mean():.2f} deg")
    print(f"Gripper accuracy: {gripper_accuracy:.2f}%")
    print(f"Legacy base MAE: {base_mae:.5f}")

print("\nEvaluation complete.")