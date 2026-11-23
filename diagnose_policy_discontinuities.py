
from pathlib import Path
import csv

import numpy as np

DATA_PATH = Path(
    "evaluation/startup_command_audit.npz"
)

OUTPUT_CSV = Path(
    "evaluation/policy_discontinuities.csv"
)

SAMPLE_RATE_HZ = 5.0

# Diagnostic thresholds only.
# These are NOT verified Galbot safety limits.
POSITION_STEP_THRESHOLD = 0.05       # metres
ORIENTATION_STEP_THRESHOLD = 15.0   # degrees
STARTUP_BASE_THRESHOLD = 0.05       # m/s

ARM_CONFIG = [
    ("Left", 0, 3),
    ("Right", 7, 10),
]


def quaternion_angle(q1, q2):
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)

    n1 = np.linalg.norm(q1)
    n2 = np.linalg.norm(q2)

    if n1 < 1e-8 or n2 < 1e-8:
        raise ValueError("Invalid quaternion")

    dot = abs(np.dot(q1 / n1, q2 / n2))
    dot = np.clip(dot, 0.0, 1.0)

    return float(np.degrees(2 * np.arccos(dot)))


def main():
    print("===== ECM 2027 POLICY DISCONTINUITY AUDIT =====")

    with np.load(DATA_PATH) as data:
        predicted = data["predicted_actions"].copy()
        recorded = data["recorded_actions"].copy()

    if predicted.shape != recorded.shape:
        raise ValueError("Mismatched prediction and reference shapes")

    if predicted.ndim != 2 or predicted.shape[1] != 19:
        raise ValueError("Expected Nx19 actions")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain non-finite values")

    events = []

    for name, pos_index, quat_index in ARM_CONFIG:
        position_steps = []
        rotation_steps = []

        for i in range(1, len(predicted)):
            position_change = float(
                np.linalg.norm(
                    predicted[i, pos_index:pos_index + 3]
                    - predicted[i - 1, pos_index:pos_index + 3]
                )
            )

            rotation_change = quaternion_angle(
                predicted[i - 1, quat_index:quat_index + 4],
                predicted[i, quat_index:quat_index + 4]
            )

            position_steps.append(position_change)
            rotation_steps.append(rotation_change)

            if (
                position_change > POSITION_STEP_THRESHOLD
                or rotation_change > ORIENTATION_STEP_THRESHOLD
            ):
                events.append({
                    "arm": name,
                    "frame_before": i - 1,
                    "frame_after": i,
                    "time_s": round(i / SAMPLE_RATE_HZ, 3),
                    "position_step_m": round(position_change, 6),
                    "rotation_step_deg": round(rotation_change, 4),
                })

        max_pos_i = int(np.argmax(position_steps)) + 1
        max_rot_i = int(np.argmax(rotation_steps)) + 1

        print(f"\n{name.upper()} ARM")
        print(
            f"Largest position step: "
            f"{max(position_steps):.4f} m "
            f"at {max_pos_i / SAMPLE_RATE_HZ:.2f} s"
        )
        print(
            f"Largest orientation step: "
            f"{max(rotation_steps):.2f} deg "
            f"at {max_rot_i / SAMPLE_RATE_HZ:.2f} s"
        )

    # Check the initial base command.
    base = predicted[0, 16:19]
    initial_linear_speed = float(
        np.linalg.norm(base[:2])
    )

    recorded_base = recorded[0, 16:19]

    print("\n===== INITIAL BASE COMMAND =====")
    print("Recorded:", recorded_base)
    print("Predicted:", base)
    print(
        "Predicted planar speed:",
        f"{initial_linear_speed:.4f} m/s"
    )

    startup_base_flag = (
        initial_linear_speed > STARTUP_BASE_THRESHOLD
    )

    print("\n===== DIAGNOSTIC SUMMARY =====")
    print("Arm-transition events:", len(events))
    print("Startup base-motion flag:", startup_base_flag)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "arm",
                "frame_before",
                "frame_after",
                "time_s",
                "position_step_m",
                "rotation_step_deg",
            ]
        )

        writer.writeheader()
        writer.writerows(events)

    print("\nSaved:", OUTPUT_CSV)

    if startup_base_flag or events:
        print("\nSTATUS: NEEDS INVESTIGATION")
        print("Policy must remain in offline-test mode.")
    else:
        print("\nSTATUS: DIAGNOSTIC THRESHOLDS PASSED")
        print("Physical safety is still unverified.")

    print("\nSTEP 50 DIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()
