
from pathlib import Path
import csv

import numpy as np
import torch

from offline_policy_adapter import RobotPolicy


DATA_PATH = Path(
    "training_data/open_chamber/opening_dataset.npz"
)

MODEL_PATHS = {
    "V1": "models/robotics_aware_lstm.pt",
    "V2": "models/robotics_aware_lstm_v2.pt",
}

OUTPUT_DIR = Path("evaluation/v1_v2_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FPS = 5.0
ARMS = {"Left": (0, 3), "Right": (7, 10)}

torch.set_num_threads(4)


def quaternion_angle(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    dot = np.clip(abs(np.dot(a, b)), 0.0, 1.0)

    return float(np.degrees(2 * np.arccos(dot)))


def legacy_to_native(actions):
    actions = np.asarray(actions, dtype=np.float64)

    if actions.shape[1] == 19:
        return actions.copy()

    if actions.shape[1] != 20:
        raise ValueError("Expected 19D or 20D actions")

    result = np.zeros((len(actions), 19), dtype=np.float64)
    result[:, :16] = actions[:, :16]

    w1, w2, w3, w4 = actions[:, 16:20].T

    result[:, 16] = (w1+w2+w3+w4)/4
    result[:, 17] = (-w1+w2+w3-w4)/4
    result[:, 18] = (-w1+w2-w3+w4)/4

    return result


def stream_model(path, images):
    policy = RobotPolicy(path)
    policy.reset()

    commands = []

    for image in images:
        action = policy.predict(image)

        if action.shape != (19,):
            raise ValueError("Invalid action shape")

        if not np.isfinite(action).all():
            raise ValueError("Non-finite predicted action")

        commands.append(action.copy())

    return np.stack(commands).astype(np.float64)


def analyze_arm(actions, reference, pos_start, quat_start):
    positions = actions[:, pos_start:pos_start+3]
    quats = actions[:, quat_start:quat_start+4]

    ref_pos = reference[:, pos_start:pos_start+3]
    ref_quats = reference[:, quat_start:quat_start+4]

    errors = np.array([
        quaternion_angle(quats[i], ref_quats[i])
        for i in range(len(actions))
    ])

    steps = np.array([
        quaternion_angle(quats[i-1], quats[i])
        for i in range(1, len(actions))
    ])

    position_errors = np.linalg.norm(
        positions - ref_pos, axis=1
    )

    return {
        "mean_rot": float(errors.mean()),
        "max_rot": float(errors.max()),
        "max_step": float(steps.max()),
        "max_step_time": float((steps.argmax()+1)/FPS),
        "mean_pos": float(position_errors.mean()),
        "rotation_errors": errors,
        "rotation_steps": steps,
    }


def main():
    print("===== ECM 2027 V1 VS V2 STREAM COMPARISON =====")

    with np.load(DATA_PATH) as data:
        images = data["images"].copy()
        recorded = data["actions"].copy()

    reference = legacy_to_native(recorded)

    predictions = {
        name: stream_model(path, images)
        for name, path in MODEL_PATHS.items()
    }

    print("Samples:", len(images))
    print("Duration:", len(images)/FPS, "s")

    results = {}
    rows = []

    for name, actions in predictions.items():
        results[name] = {}

        print(f"\n===== {name} =====")

        for arm, (p, q) in ARMS.items():
            m = analyze_arm(actions, reference, p, q)
            results[name][arm] = m

            print(f"\n{arm} arm")
            print(f"Mean orientation error: {m['mean_rot']:.3f} deg")
            print(f"Maximum orientation error: {m['max_rot']:.3f} deg")
            print(f"Maximum rotation step: {m['max_step']:.3f} deg")
            print(f"Time of largest step: {m['max_step_time']:.2f} s")
            print(f"Mean position error: {m['mean_pos']:.4f} m")

            for i in (19, 20, 21, 22):
                step = (
                    m["rotation_steps"][i-1]
                    if i > 0 else 0.0
                )

                print(
                    f"  t={i/FPS:.1f}s: "
                    f"step={step:.3f} deg, "
                    f"error={m['rotation_errors'][i]:.3f} deg"
                )

        base = actions[0, 16:19]
        speed = float(np.linalg.norm(base[:2]))

        print("\nStartup base:", np.round(base, 5))
        print("Startup planar speed:", round(speed, 5), "m/s")

        for i in range(len(actions)):
            row = {
                "model": name,
                "frame": i,
                "time_s": i / FPS
            }

            for arm in ARMS:
                m = results[name][arm]

                row[f"{arm}_rotation_error_deg"] = (
                    m["rotation_errors"][i]
                )

                row[f"{arm}_rotation_step_deg"] = (
                    m["rotation_steps"][i-1]
                    if i > 0 else 0.0
                )

            rows.append(row)

    print("\n===== DIRECT COMPARISON =====")

    for arm in ARMS:
        v1 = results["V1"][arm]
        v2 = results["V2"][arm]

        print(f"\n{arm} arm")
        print(
            "Maximum step V1 -> V2:",
            f"{v1['max_step']:.3f} -> "
            f"{v2['max_step']:.3f} deg"
        )

        print(
            "Mean orientation error V1 -> V2:",
            f"{v1['mean_rot']:.3f} -> "
            f"{v2['mean_rot']:.3f} deg"
        )

    with (OUTPUT_DIR / "stream_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        OUTPUT_DIR / "stream_predictions.npz",
        v1=predictions["V1"],
        v2=predictions["V2"],
        reference=reference
    )

    print("\nSaved results to:", OUTPUT_DIR)
    print("No checkpoints modified.")
    print("No simulator commands executed.")
    print("\nSTEP 56 COMPLETE")


if __name__ == "__main__":
    main()
