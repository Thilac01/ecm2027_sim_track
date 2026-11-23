
from pathlib import Path
import csv
import json

import numpy as np
import torch

from offline_policy_adapter import RobotPolicy


ROOT = Path(__file__).resolve().parent

MODEL = ROOT / "models" / "full_episode_lstm_v3.pt"

DATA = (
    ROOT / "training_data"
    / "full_episode_5hz"
    / "full_episode_dataset.npz"
)

OUTPUT = ROOT / "evaluation" / "v3_integration"
OUTPUT.mkdir(parents=True, exist_ok=True)

FPS = 5.0
SEQ = 4

torch.set_num_threads(4)


def quaternion_angle(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na < 1e-8 or nb < 1e-8:
        return np.nan

    dot = abs(np.dot(a / na, b / nb))
    dot = np.clip(dot, 0.0, 1.0)

    return float(
        np.degrees(2.0 * np.arccos(dot))
    )


def native_actions(actions):
    if actions.shape[1] != 20:
        raise ValueError("Expected Nx20 source actions")

    result = np.zeros(
        (len(actions), 19),
        dtype=np.float64
    )

    result[:, :16] = actions[:, :16]

    w1, w2, w3, w4 = actions[:, 16:20].T

    result[:, 16] = (w1+w2+w3+w4)/4
    result[:, 17] = (-w1+w2+w3-w4)/4
    result[:, 18] = (-w1+w2-w3+w4)/4

    return result


def gripper_metrics(predicted, reference):
    actual_closed = reference[:, 15] < 0
    predicted_closed = predicted[:, 15] < 0

    tp = int(np.sum(
        actual_closed & predicted_closed
    ))

    tn = int(np.sum(
        ~actual_closed & ~predicted_closed
    ))

    fp = int(np.sum(
        ~actual_closed & predicted_closed
    ))

    fn = int(np.sum(
        actual_closed & ~predicted_closed
    ))

    accuracy = (tp + tn) / max(
        len(reference), 1
    )

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def arm_metrics(predicted, reference, p, q):
    pos_error = np.linalg.norm(
        predicted[:, p:p+3]
        - reference[:, p:p+3],
        axis=1
    )

    angles = np.array([
        quaternion_angle(
            predicted[i, q:q+4],
            reference[i, q:q+4]
        )
        for i in range(len(predicted))
    ])

    steps = np.array([
        quaternion_angle(
            predicted[i-1, q:q+4],
            predicted[i, q:q+4]
        )
        for i in range(1, len(predicted))
    ])

    raw_position_steps = np.linalg.norm(
        np.diff(
            predicted[:, p:p+3],
            axis=0
        ),
        axis=1
    )

    return {
        "mean_position_error_m": float(
            np.mean(pos_error)
        ),
        "max_position_error_m": float(
            np.max(pos_error)
        ),
        "mean_rotation_error_deg": float(
            np.nanmean(angles)
        ),
        "max_rotation_error_deg": float(
            np.nanmax(angles)
        ),
        "max_rotation_step_deg": float(
            np.nanmax(steps)
        ),
        "max_position_step_m": float(
            np.max(raw_position_steps)
        ),
        "max_rotation_step_time_s": float(
            (np.nanargmax(steps) + 1) / FPS
        ),
    }


def find_transitions(values):
    return (
        np.flatnonzero(
            values[1:] != values[:-1]
        ) + 1
    ).tolist()


def main():
    print("===== ECM 2027 V3 INTEGRATION PREFLIGHT =====")

    if not MODEL.exists():
        raise FileNotFoundError(MODEL)

    if not DATA.exists():
        raise FileNotFoundError(DATA)

    checkpoint = torch.load(
        MODEL,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["training_objective"] != "full_episode_v3":
        raise RuntimeError(
            "Unexpected checkpoint training objective"
        )

    if checkpoint.get("gripper_encoding") != (
        "positive_open_negative_close"
    ):
        raise RuntimeError(
            "V3 gripper convention is not confirmed"
        )

    if int(checkpoint["sequence_length"]) != SEQ:
        raise RuntimeError(
            "Incorrect sequence length"
        )

    with np.load(DATA) as dataset:
        images = dataset["first_person_images"].copy()
        actions = dataset["actions"].copy()
        frame_ids = dataset["frame_ids"].copy()

    if images.shape[1:] != (120, 160, 3):
        raise RuntimeError(
            "Unexpected image shape"
        )

    if actions.shape != (len(images), 20):
        raise RuntimeError(
            "Invalid source action shape"
        )

    if not np.array_equal(
        np.diff(frame_ids),
        np.full(len(frame_ids)-1, 6)
    ):
        raise RuntimeError(
            "Dataset is not regular at 5 Hz"
        )

    reference = native_actions(actions)

    policy = RobotPolicy(str(MODEL))
    policy.reset()

    predictions = []

    print("Checkpoint:", MODEL.name)
    print("Frames:", len(images))
    print("Sampling rate:", FPS, "Hz")
    print("\nRunning offline inference...")

    for i, image in enumerate(images):
        action = np.asarray(
            policy.predict(image),
            dtype=np.float64
        ).reshape(-1)

        if action.shape != (19,):
            raise RuntimeError(
                f"Frame {i}: invalid action shape "
                f"{action.shape}"
            )

        if not np.isfinite(action).all():
            raise RuntimeError(
                f"Frame {i}: non-finite action"
            )

        for start in (3, 10):
            norm = np.linalg.norm(
                action[start:start+4]
            )

            if not (0.999 <= norm <= 1.001):
                raise RuntimeError(
                    f"Frame {i}: quaternion not normalized "
                    f"(norm={norm})"
                )

        if not np.all(
            np.isin(
                action[14:16],
                [-1.0, 1.0]
            )
        ):
            raise RuntimeError(
                f"Frame {i}: invalid gripper command"
            )

        predictions.append(action)

        if (i + 1) % 250 == 0:
            print(
                f"Processed {i+1}/{len(images)} frames",
                flush=True
            )

    predicted = np.stack(predictions)

    # Confirm that reset clears LSTM history.
    policy.reset()

    reset_action = np.asarray(
        policy.predict(images[0]),
        dtype=np.float64
    ).reshape(-1)

    reset_difference = float(
        np.max(
            np.abs(
                reset_action - predicted[0]
            )
        )
    )

    print("\n===== RESET TEST =====")
    print(
        "First-action difference after reset:",
        reset_difference
    )

    if reset_difference > 1e-5:
        raise RuntimeError(
            "History reset did not reproduce "
            "the initial action"
        )

    left = arm_metrics(
        predicted, reference, 0, 3
    )

    right = arm_metrics(
        predicted, reference, 7, 10
    )

    gripper = gripper_metrics(
        predicted, reference
    )

    # Same chronological test region as V3 training.
    n = len(predicted)
    test_start = int(n * 0.85) + SEQ

    test_gripper = gripper_metrics(
        predicted[test_start:],
        reference[test_start:]
    )

    initial_base = predicted[0, 16:19]

    initial_speed = float(
        np.linalg.norm(initial_base[:2])
    )

    predicted_closures = (
        predicted[:, 15] < 0
    )

    actual_closures = (
        reference[:, 15] < 0
    )

    predicted_transitions = find_transitions(
        predicted_closures
    )

    reference_transitions = find_transitions(
        actual_closures
    )

    base_errors = np.abs(
        predicted[:, 16:19]
        - reference[:, 16:19]
    )

    print("\n===== ARM RESULTS =====")

    for name, metrics in [
        ("Left", left),
        ("Right", right)
    ]:
        print(f"\n{name.upper()} ARM")

        for key, value in metrics.items():
            print(f"{key}: {value:.6f}")

    print("\n===== RIGHT-GRIPPER RESULTS =====")

    print(
        "Full-stream accuracy:",
        f"{gripper['accuracy']*100:.2f}%"
    )
    print(
        "Full-stream F1:",
        f"{gripper['f1']:.4f}"
    )

    print(
        "Held-out accuracy:",
        f"{test_gripper['accuracy']*100:.2f}%"
    )
    print(
        "Held-out precision:",
        f"{test_gripper['precision']:.4f}"
    )
    print(
        "Held-out recall:",
        f"{test_gripper['recall']:.4f}"
    )
    print(
        "Held-out F1:",
        f"{test_gripper['f1']:.4f}"
    )

    print(
        "Reference transitions:",
        len(reference_transitions)
    )
    print(
        "Predicted transitions:",
        len(predicted_transitions)
    )

    print("\n===== BASE RESULTS =====")
    print(
        "Initial command:",
        np.round(initial_base, 6)
    )
    print(
        "Initial planar speed:",
        f"{initial_speed:.6f} m/s"
    )
    print(
        "Mean native base MAE:",
        f"{base_errors.mean():.6f}"
    )

    report = {
        "checkpoint": str(MODEL),
        "frames": len(images),
        "source_fps": FPS,
        "test_start_sample": test_start,
        "reset_difference": reset_difference,
        "left_arm": left,
        "right_arm": right,
        "full_gripper": gripper,
        "heldout_gripper": test_gripper,
        "initial_base": initial_base.tolist(),
        "initial_planar_speed": initial_speed,
        "base_mae": float(
            base_errors.mean()
        ),
        "reference_gripper_transitions": (
            reference_transitions
        ),
        "predicted_gripper_transitions": (
            predicted_transitions
        ),
        "offline_shape_checks_passed": True,
        "simulator_verified": False,
        "ik_frame_verified": False,
        "collision_safety_verified": False,
    }

    np.savez_compressed(
        OUTPUT / "v3_predictions.npz",
        predictions=predicted.astype(np.float32),
        reference=reference.astype(np.float32),
        frame_ids=frame_ids
    )

    (OUTPUT / "preflight_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    with (
        OUTPUT / "gripper_transitions.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "source",
            "sample",
            "time_s",
            "state"
        ])

        for source, transitions, states in [
            (
                "reference",
                reference_transitions,
                actual_closures
            ),
            (
                "predicted",
                predicted_transitions,
                predicted_closures
            )
        ]:
            for i in transitions:
                writer.writerow([
                    source,
                    i,
                    round(i/FPS, 3),
                    "CLOSE" if states[i] else "OPEN"
                ])

    print("\n===== FINAL STATUS =====")
    print("PASS: Checkpoint metadata")
    print("PASS: 19D output shape")
    print("PASS: Finite commands")
    print("PASS: Unit quaternion output")
    print("PASS: Binary gripper commands")
    print("PASS: History reset reproducibility")

    print("\nNOT VERIFIED:")
    print("- IK target coordinate frame")
    print("- Initial physical arm poses")
    print("- Workspace and collision safety")
    print("- Complete chamber-maintenance task")

    print("\nSaved:", OUTPUT)
    print("No model checkpoints modified.")
    print("No simulator actions executed.")
    print("\nMILESTONE A PREFLIGHT COMPLETE")


if __name__ == "__main__":
    main()
