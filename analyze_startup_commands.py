
from pathlib import Path

import numpy as np


DATA_PATH = Path(
    "training_data/open_chamber/opening_dataset.npz"
)

PREDICTION_PATH = Path(
    "evaluation/offline_policy_stream.npz"
)

OUTPUT_PATH = Path(
    "evaluation/startup_command_audit.npz"
)

SAMPLE_RATE_HZ = 5.0
DT = 1.0 / SAMPLE_RATE_HZ

ARM_CONFIG = [
    ("Left arm", 0, 3),
    ("Right arm", 7, 10),
]


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)

    norm = np.linalg.norm(q, axis=-1, keepdims=True)

    if np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion in dataset")

    return q / norm


def angle_between_quats(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)

    dots = np.abs(
        np.sum(q1 * q2, axis=-1)
    )

    dots = np.clip(dots, 0.0, 1.0)

    return np.degrees(
        2.0 * np.arccos(dots)
    )


def convert_legacy_actions(actions):
    actions = np.asarray(
        actions,
        dtype=np.float64
    )

    if actions.ndim != 2:
        raise ValueError("Actions must be 2D")

    if actions.shape[1] == 19:
        return actions.copy()

    if actions.shape[1] != 20:
        raise ValueError(
            "Expected legacy 20D or native 19D actions"
        )

    result = np.zeros(
        (len(actions), 19),
        dtype=np.float64
    )

    result[:, :16] = actions[:, :16]

    w1, w2, w3, w4 = (
        actions[:, 16],
        actions[:, 17],
        actions[:, 18],
        actions[:, 19],
    )

    result[:, 16] = (w1 + w2 + w3 + w4) / 4.0
    result[:, 17] = (-w1 + w2 + w3 - w4) / 4.0
    result[:, 18] = (-w1 + w2 - w3 + w4) / 4.0

    return result


def show_vector(name, value):
    formatted = np.array2string(
        np.asarray(value),
        precision=5,
        suppress_small=True
    )
    print(f"{name}: {formatted}")


def report_arm(name, pos_start, quat_start, ref, pred):
    ref_pos = ref[:, pos_start:pos_start + 3]
    pred_pos = pred[:, pos_start:pos_start + 3]

    ref_q = ref[:, quat_start:quat_start + 4]
    pred_q = pred[:, quat_start:quat_start + 4]

    position_errors = np.linalg.norm(
        pred_pos - ref_pos,
        axis=1
    )

    orientation_errors = angle_between_quats(
        pred_q, ref_q
    )

    changes = np.linalg.norm(
        np.diff(pred_pos, axis=0),
        axis=1
    )

    rotations = angle_between_quats(
        pred_q[1:],
        pred_q[:-1]
    )

    print("\n" + "=" * 55)
    print(name.upper())
    print("=" * 55)

    show_vector(
        "Recorded initial position (m)",
        ref_pos[0]
    )

    show_vector(
        "Predicted initial position (m)",
        pred_pos[0]
    )

    print(
        "Initial position difference:",
        f"{position_errors[0]:.6f} m"
    )

    show_vector(
        "Recorded initial quaternion (xyzw)",
        normalize_quat(ref_q[0])
    )

    show_vector(
        "Predicted initial quaternion (xyzw)",
        normalize_quat(pred_q[0])
    )

    print(
        "Initial orientation difference:",
        f"{orientation_errors[0]:.4f} deg"
    )

    print(
        "Mean position error:",
        f"{position_errors.mean():.6f} m"
    )

    print(
        "Maximum position error:",
        f"{position_errors.max():.6f} m"
    )

    print(
        "Mean orientation error:",
        f"{orientation_errors.mean():.4f} deg"
    )

    print(
        "Maximum orientation error:",
        f"{orientation_errors.max():.4f} deg"
    )

    print(
        "Maximum target position step:",
        f"{changes.max():.6f} m"
    )

    print(
        "Maximum position target-change rate:",
        f"{changes.max() / DT:.6f} m/s"
    )

    print(
        "Maximum orientation step:",
        f"{rotations.max():.4f} deg"
    )

    print(
        "Maximum orientation target-change rate:",
        f"{rotations.max() / DT:.4f} deg/s"
    )

    return {
        "position_errors": position_errors,
        "orientation_errors": orientation_errors,
        "position_steps": changes,
        "orientation_steps": rotations,
    }


def main():
    print("===== ECM 2027 STARTUP COMMAND AUDIT =====")

    with np.load(DATA_PATH) as data:
        recorded = np.asarray(
            data["actions"],
            dtype=np.float64
        )

    with np.load(PREDICTION_PATH) as data:
        predicted = np.asarray(
            data["actions"],
            dtype=np.float64
        )

    recorded = convert_legacy_actions(recorded)
    predicted = convert_legacy_actions(predicted)

    if recorded.shape != predicted.shape:
        raise ValueError(
            f"Shape mismatch: recorded {recorded.shape}, "
            f"predicted {predicted.shape}. "
            "Verify that both files contain the same "
            "sample sequence before comparing."
        )

    if recorded.shape[0] < 2:
        raise ValueError(
            "At least two samples are needed"
        )

    if not np.isfinite(recorded).all():
        raise ValueError(
            "Recorded actions contain invalid values"
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Predictions contain invalid values"
        )

    print("Samples:", len(recorded))
    print("Action dimension:", recorded.shape[1])
    print("Sampling rate:", SAMPLE_RATE_HZ, "Hz")

    results = {}

    for name, pos_start, quat_start in ARM_CONFIG:
        measurements = report_arm(
            name, pos_start, quat_start,
            recorded, predicted
        )

        prefix = "left" if pos_start == 0 else "right"

        for key, value in measurements.items():
            results[f"{prefix}_{key}"] = value

    print("\n" + "=" * 55)
    print("BASE VELOCITY COMPARISON")
    print("=" * 55)

    base_errors = np.abs(
        predicted[:, 16:19] -
        recorded[:, 16:19]
    )

    show_vector(
        "Recorded initial base command",
        recorded[0, 16:19]
    )

    show_vector(
        "Predicted initial base command",
        predicted[0, 16:19]
    )

    show_vector(
        "Mean absolute base error",
        base_errors.mean(axis=0)
    )

    print("\n" + "=" * 55)
    print("GRIPPER COMPARISON")
    print("=" * 55)

    for channel, name in [(14, "Left"), (15, "Right")]:
        recorded_closed = recorded[:, channel] < 0
        predicted_closed = predicted[:, channel] < 0

        print(f"\n{name} gripper")
        print(
            "Recorded closed samples:",
            int(recorded_closed.sum())
        )
        print(
            "Predicted closed samples:",
            int(predicted_closed.sum())
        )
        print(
            "Agreement:",
            f"{np.mean(recorded_closed == predicted_closed)*100:.2f}%"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_PATH,
        recorded_actions=recorded,
        predicted_actions=predicted,
        base_errors=base_errors,
        **results
    )

    print("\n===== AUDIT STATUS =====")
    print("Numerical comparison: COMPLETE")
    print("Real robot initial pose: NOT VERIFIED")
    print("IK target frame: NOT VERIFIED")
    print("Workspace reachability: NOT VERIFIED")
    print("Collision safety: NOT VERIFIED")

    print("\nSaved:", OUTPUT_PATH)
    print("No simulator commands were executed.")


if __name__ == "__main__":
    main()
