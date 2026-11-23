
from pathlib import Path
import csv

import numpy as np
import torch

from test_quaternion_recovery import (
    load_predictions,
    normalize,
    angle_deg,
)

AUDIT_PATH = Path(
    "evaluation/startup_command_audit.npz"
)

OUTPUT_PATH = Path(
    "evaluation/quaternion_recovery/threshold_sweep.csv"
)

THRESHOLDS = [
    0.0,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
]

torch.set_num_threads(4)

def recover_orientations(raw_actions, start, threshold):
    """
    Offline recovery experiment.

    If raw quaternion norm is below threshold,
    hold the previously accepted orientation.

    This is not a physical safety controller.
    """
    output = []
    previous = None
    held_frames = []

    for i, action in enumerate(raw_actions):
        raw_q = action[start:start + 4]

        norm = float(np.linalg.norm(raw_q))
        q = normalize(raw_q)

        if q is None:
            raise ValueError(
                f"Invalid quaternion at sample {i}"
            )

        if norm < threshold and previous is not None:
            q = previous.copy()
            held_frames.append(i)
        elif previous is not None:
            if np.dot(q, previous) < 0:
                q = -q

        output.append(q.copy())
        previous = q.copy()

    return np.stack(output), held_frames

def calculate_metrics(predicted, reference):
    if predicted.shape != reference.shape:
        raise ValueError("Quaternion sequence shape mismatch")

    errors = np.array([
        angle_deg(predicted[i], reference[i])
        for i in range(len(predicted))
    ])

    steps = np.array([
        angle_deg(predicted[i - 1], predicted[i])
        for i in range(1, len(predicted))
    ])

    return {
        "mean_error_deg": float(np.mean(errors)),
        "max_error_deg": float(np.max(errors)),
        "max_step_deg": float(np.max(steps)),
        "p95_step_deg": float(np.percentile(steps, 95)),
    }

def main():
    print("===== ECM 2027 QUATERNION THRESHOLD SWEEP =====")

    raw_actions = load_predictions()

    with np.load(AUDIT_PATH) as data:
        reference_actions = data["recorded_actions"].copy()
        saved_actions = data["predicted_actions"].copy()

    if len(raw_actions) != len(reference_actions):
        raise ValueError("Sequence lengths do not match")

    if len(saved_actions) != len(reference_actions):
        raise ValueError("Saved action lengths do not match")

    print("Samples:", len(raw_actions))
    print("Thresholds:", THRESHOLDS)

    rows = []

    for threshold in THRESHOLDS:
        print(f"\n===== THRESHOLD {threshold:.2f} =====")

        for arm, start in [("Left", 3), ("Right", 10)]:
            predicted, held_frames = recover_orientations(
                raw_actions,
                start,
                threshold
            )

            reference = reference_actions[
                :, start:start + 4
            ]

            metrics = calculate_metrics(
                predicted,
                reference
            )

            row = {
                "threshold": threshold,
                "arm": arm,
                "held_frames": len(held_frames),
                "held_indices": ";".join(
                    str(i) for i in held_frames
                ),
                **metrics
            }

            rows.append(row)

            print(
                f"{arm:5s} | "
                f"held={len(held_frames):3d} | "
                f"mean error={metrics['mean_error_deg']:7.3f} deg | "
                f"max error={metrics['max_error_deg']:7.3f} deg | "
                f"max step={metrics['max_step_deg']:7.3f} deg"
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== BASELINE COMPARISON =====")

    for arm in ("Left", "Right"):
        baseline = next(
            row for row in rows
            if row["arm"] == arm
            and row["threshold"] == 0.0
        )

        print(
            f"{arm} baseline: "
            f"mean={baseline['mean_error_deg']:.3f} deg, "
            f"max step={baseline['max_step_deg']:.3f} deg"
        )

        improving = [
            row for row in rows
            if row["arm"] == arm
            and row["max_step_deg"] < baseline["max_step_deg"]
            and row["mean_error_deg"] <= baseline["mean_error_deg"]
        ]

        if improving:
            candidate = min(
                improving,
                key=lambda r: (
                    r["max_step_deg"],
                    r["max_error_deg"]
                )
            )

            print(
                f"Best measured candidate for {arm} "
                f"under these criteria: "
                f"{candidate['threshold']:.2f}"
            )
        else:
            print(
                f"No tested threshold improves both "
                f"maximum step and mean error for {arm}"
            )

    print("\nSaved:", OUTPUT_PATH)
    print("No model weights changed.")
    print("No live policy modified.")
    print("No simulator actions executed.")
    print("\nSTEP 54 COMPLETE")

if __name__ == "__main__":
    main()