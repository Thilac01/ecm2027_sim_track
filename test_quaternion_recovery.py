
from pathlib import Path
import csv

import cv2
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

OUTPUT_DIR = Path("evaluation/quaternion_recovery")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Experimental threshold, NOT a physical safety limit.
MIN_RAW_QUAT_NORM = 0.5

torch.set_num_threads(4)

def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def normalize(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)

    if not np.isfinite(norm) or norm < 1e-8:
        return None

    return q / norm

def angle_deg(q1, q2):
    a = normalize(q1)
    b = normalize(q2)

    if a is None or b is None:
        return np.nan

    dot = np.clip(abs(np.dot(a, b)), 0, 1)
    return float(np.degrees(2 * np.arccos(dot)))

def load_predictions():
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

    mean = to_numpy(
        checkpoint["action_mean"]
    ).astype(np.float64)

    std = to_numpy(
        checkpoint["action_std"]
    ).astype(np.float64)

    seq_len = int(checkpoint["sequence_length"])

    with np.load(DATA_PATH) as dataset:
        images = dataset["images"].copy()

    frames = []

    for image in images:
        image = cv2.resize(
            image,
            (160, 120),
            interpolation=cv2.INTER_AREA
        )

        image = (
            image.astype(np.float32) / 255.0
        )

        frames.append(
            np.transpose(image, (2, 0, 1)).copy()
        )

    frames = np.stack(frames)
    predictions = []

    with torch.no_grad():
        for i in range(len(frames)):
            indices = [
                max(0, i - seq_len + 1 + k)
                for k in range(seq_len)
            ]

            x = torch.from_numpy(
                frames[indices][None]
            )

            y = to_numpy(model(x))[0]

            predictions.append(
                y.astype(np.float64) * std + mean
            )

    return np.stack(predictions)

def evaluate_arm(raw, reference, start, name):
    previous = None
    original = []
    recovered = []
    low_norm_frames = []

    for i, action in enumerate(raw):
        q_raw = action[start:start + 4]
        norm = np.linalg.norm(q_raw)

        q_normalized = normalize(q_raw)

        if q_normalized is None:
            raise ValueError(
                f"{name}: invalid quaternion at frame {i}"
            )

        original.append(q_normalized)

        if norm < MIN_RAW_QUAT_NORM:
            low_norm_frames.append(i)

            # Never use future reference actions as fallback.
            # First-frame fallback cannot be safely inferred.
            if previous is None:
                q_used = q_normalized
            else:
                q_used = previous.copy()
        else:
            q_used = q_normalized

            if previous is not None:
                if np.dot(q_used, previous) < 0:
                    q_used = -q_used

        recovered.append(q_used)
        previous = q_used.copy()

    original = np.stack(original)
    recovered = np.stack(recovered)

    ref = reference[:, start:start + 4]

    original_errors = np.array([
        angle_deg(original[i], ref[i])
        for i in range(len(ref))
    ])

    recovered_errors = np.array([
        angle_deg(recovered[i], ref[i])
        for i in range(len(ref))
    ])

    original_steps = np.array([
        angle_deg(original[i - 1], original[i])
        for i in range(1, len(original))
    ])

    recovered_steps = np.array([
        angle_deg(recovered[i - 1], recovered[i])
        for i in range(1, len(recovered))
    ])

    print(f"\n===== {name.upper()} ARM =====")
    print(
        "Frames below raw-norm threshold:",
        len(low_norm_frames)
    )
    print("First flagged frames:", low_norm_frames[:30])

    print(
        "Original maximum rotation step:",
        f"{original_steps.max():.3f} deg"
    )
    print(
        "Recovery maximum rotation step:",
        f"{recovered_steps.max():.3f} deg"
    )

    print(
        "Original mean orientation error:",
        f"{original_errors.mean():.3f} deg"
    )
    print(
        "Recovery mean orientation error:",
        f"{recovered_errors.mean():.3f} deg"
    )

    print(
        "Original maximum orientation error:",
        f"{original_errors.max():.3f} deg"
    )
    print(
        "Recovery maximum orientation error:",
        f"{recovered_errors.max():.3f} deg"
    )

    return {
        "original": original,
        "recovered": recovered,
        "original_errors": original_errors,
        "recovered_errors": recovered_errors,
        "original_steps": original_steps,
        "recovered_steps": recovered_steps,
        "low_norm_frames": low_norm_frames
    }

def main():
    print("===== ECM 2027 QUATERNION RECOVERY TEST =====")
    print("Raw-norm threshold:", MIN_RAW_QUAT_NORM)

    raw = load_predictions()

    with np.load(AUDIT_PATH) as data:
        reference = data["recorded_actions"].copy()
        saved = data["predicted_actions"].copy()

    assert raw.shape == (len(reference), 20)
    assert saved.shape == (len(reference), 19)

    results = {}

    for name, start in [
        ("left", 3),
        ("right", 10)
    ]:
        results[name] = evaluate_arm(
            raw, reference, start, name
        )

        # Ensure reconstruction matches the previously
        # saved policy rotation before drawing conclusions.
        mismatch = max(
            angle_deg(
                results[name]["original"][i],
                saved[i, start:start + 4]
            )
            for i in range(len(raw))
        )

        print(
            "Maximum reconstructed-vs-saved mismatch:",
            f"{mismatch:.6f} deg"
        )

        if mismatch > 0.01:
            raise RuntimeError(
                "Reconstructed commands differ from "
                "saved policy commands"
            )

    rows = []

    for i in range(len(raw)):
        row = {
            "frame": i,
            "time_s": i / 5.0
        }

        for name, start in [
            ("left", 3),
            ("right", 10)
        ]:
            r = results[name]

            row[f"{name}_raw_norm"] = float(
                np.linalg.norm(raw[i, start:start+4])
            )

            row[f"{name}_original_error_deg"] = (
                float(r["original_errors"][i])
            )

            row[f"{name}_recovered_error_deg"] = (
                float(r["recovered_errors"][i])
            )

            row[f"{name}_original_step_deg"] = (
                float(r["original_steps"][i-1])
                if i > 0 else 0.0
            )

            row[f"{name}_recovered_step_deg"] = (
                float(r["recovered_steps"][i-1])
                if i > 0 else 0.0
            )

            row[f"{name}_recovery_used"] = (
                int(i in r["low_norm_frames"])
            )

        rows.append(row)

    csv_path = OUTPUT_DIR / "recovery_comparison.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        OUTPUT_DIR / "recovery_results.npz",
        original_left=results["left"]["original"],
        recovered_left=results["left"]["recovered"],
        original_right=results["right"]["original"],
        recovered_right=results["right"]["recovered"],
    )

    print("\n===== CONCLUSION =====")
    print("Output files:", OUTPUT_DIR)
    print("No trained weights changed.")
    print("No live policy files changed.")
    print("No simulator actions executed.")
    print("\nSTEP 53 COMPLETE")

if __name__ == "__main__":
    main()