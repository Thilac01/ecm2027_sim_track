
from pathlib import Path
import csv

import numpy as np
import torch

from offline_policy_adapter import CNNLSTM

MODEL_PATH = Path("models/robotics_aware_lstm.pt")
DATA_PATH = Path(
    "training_data/open_chamber/opening_dataset.npz"
)
AUDIT_PATH = Path(
    "evaluation/startup_command_audit.npz"
)
OUTPUT_PATH = Path(
    "evaluation/raw_quaternion_diagnostic.csv"
)

torch.set_num_threads(4)

def normalize(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)

    if not np.isfinite(norm) or norm < 1e-8:
        return None

    return q / norm

def angle_deg(q1, q2):
    q1 = normalize(q1)
    q2 = normalize(q2)

    if q1 is None or q2 is None:
        return np.nan

    dot = abs(float(np.dot(q1, q2)))
    dot = np.clip(dot, 0.0, 1.0)

    return float(
        np.degrees(2.0 * np.arccos(dot))
    )

def preprocess(image):
    # The saved training images are already
    # 120 x 160 RGB.
    if image.shape != (120, 160, 3):
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    x = image.astype(np.float32) / 255.0
    return np.transpose(x, (2, 0, 1)).copy()

def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = CNNLSTM()
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    mean = np.asarray(
        checkpoint["action_mean"],
        dtype=np.float64
    )

    std = np.asarray(
        checkpoint["action_std"],
        dtype=np.float64
    )

    seq_len = int(checkpoint["sequence_length"])

    return model, mean, std, seq_len

def main():
    print("===== ECM 2027 RAW QUATERNION DIAGNOSTIC =====")

    model, mean, std, seq_len = load_model()

    with np.load(DATA_PATH) as data:
        images = data["images"].copy()

    with np.load(AUDIT_PATH) as data:
        saved_actions = data["predicted_actions"].copy()
        recorded_actions = data["recorded_actions"].copy()

    if len(images) != len(saved_actions):
        raise ValueError(
            "Image/action sample counts do not match"
        )

    frames = np.stack([
        preprocess(image) for image in images
    ])

    raw_actions = []

    print("Samples:", len(images))
    print("Sequence length:", seq_len)

    # Reconstruct the four-frame temporal
    # window used by the offline policy.
    for frame_id in range(len(frames)):
        indices = [
            max(0, frame_id - seq_len + 1 + k)
            for k in range(seq_len)
        ]

        sequence = frames[indices]

        x = torch.from_numpy(
            sequence[None]
        ).float()

        with torch.no_grad():
            normalized_action = (
                model(x).cpu().numpy()[0]
            )

        action20 = (
            normalized_action.astype(np.float64)
            * std
            + mean
        )

        raw_actions.append(action20)

    raw_actions = np.stack(raw_actions)

    rows = []

    print("\n===== CRITICAL FRAMES =====")

    for i in range(len(raw_actions)):
        row = {
            "frame": i,
            "time_s": i / 5.0
        }

        for arm, start in [
            ("left", 3),
            ("right", 10)
        ]:
            raw_q = raw_actions[i, start:start+4]
            saved_q = saved_actions[i, start:start+4]
            recorded_q = recorded_actions[i, start:start+4]

            raw_norm = float(np.linalg.norm(raw_q))

            saved_difference = angle_deg(
                raw_q, saved_q
            )

            reference_difference = angle_deg(
                raw_q, recorded_q
            )

            if i > 0:
                previous_q = raw_actions[
                    i-1, start:start+4
                ]

                raw_rotation_step = angle_deg(
                    previous_q, raw_q
                )
            else:
                raw_rotation_step = np.nan

            row[f"{arm}_raw_norm"] = raw_norm

            row[
                f"{arm}_raw_rotation_step_deg"
            ] = raw_rotation_step

            row[
                f"{arm}_saved_difference_deg"
            ] = saved_difference

            row[
                f"{arm}_reference_error_deg"
            ] = reference_difference

        rows.append(row)

        if 17 <= i <= 23:
            print(
                f"\nFrame {i}, time {i/5.0:.2f}s"
            )

            for arm in ["left", "right"]:
                print(
                    f"  {arm}: "
                    f"raw norm="
                    f"{row[f'{arm}_raw_norm']:.5f}, "
                    f"rotation step="
                    f"{row[f'{arm}_raw_rotation_step_deg']:.2f}deg, "
                    f"saved mismatch="
                    f"{row[f'{arm}_saved_difference_deg']:.3f}deg"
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

    print("\n===== GLOBAL STATISTICS =====")

    for arm in ["left", "right"]:
        norms = np.array([
            row[f"{arm}_raw_norm"]
            for row in rows
        ])

        steps = np.array([
            row[f"{arm}_raw_rotation_step_deg"]
            for row in rows
        ])

        mismatches = np.array([
            row[f"{arm}_saved_difference_deg"]
            for row in rows
        ])

        print(f"\n{arm.upper()} ARM")

        print(
            "Raw quaternion norm range:",
            f"{norms.min():.5f}",
            "to",
            f"{norms.max():.5f}"
        )

        print(
            "Maximum raw rotation step:",
            f"{np.nanmax(steps):.3f} deg"
        )

        print(
            "Maximum mismatch against saved commands:",
            f"{np.nanmax(mismatches):.5f} deg"
        )

        if np.nanmax(mismatches) > 1.0:
            print(
                "WARNING: Reconstructed model outputs "
                "do not match the saved command stream."
            )

    print("\nSaved:", OUTPUT_PATH)

    print("\n===== INTERPRETATION =====")
    print(
        "Small raw norms can make quaternion "
        "normalization sensitive to prediction errors."
    )
    print(
        "Large raw rotation steps indicate changes "
        "already present before normalization."
    )
    print(
        "Large saved-command mismatches indicate "
        "a preprocessing, temporal-history, "
        "or checkpoint mismatch."
    )

    print("\nSTEP 52 COMPLETE")
    print("No model weights changed.")
    print("No simulator actions executed.")

if __name__ == "__main__":
    main()