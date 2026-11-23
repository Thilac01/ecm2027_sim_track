
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


INPUT = Path("evaluation/startup_command_audit.npz")
OUTPUT = Path("evaluation/critical_frames")
OUTPUT.mkdir(parents=True, exist_ok=True)

FPS = 5.0
START_TIME = 3.0
END_TIME = 5.0


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)

    if np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion")

    return q / norm


def quat_angle(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)

    dot = np.abs(np.sum(q1 * q2, axis=-1))
    dot = np.clip(dot, 0.0, 1.0)

    return np.degrees(2 * np.arccos(dot))


def motion_metrics(actions, pos_start, quat_start):
    pos = actions[:, pos_start:pos_start + 3]
    quat = actions[:, quat_start:quat_start + 4]

    pos_steps = np.linalg.norm(
        np.diff(pos, axis=0), axis=1
    )

    rotation_steps = quat_angle(
        quat[:-1], quat[1:]
    )

    # Prepend NaN because the first sample
    # has no previous command.
    return (
        np.r_[np.nan, pos_steps],
        np.r_[np.nan, rotation_steps]
    )


def main():
    print("===== ECM 2027 CRITICAL-FRAME ANALYSIS =====")

    with np.load(INPUT) as data:
        recorded = data["recorded_actions"].copy()
        predicted = data["predicted_actions"].copy()

    if recorded.shape != predicted.shape:
        raise ValueError("Recorded/predicted shape mismatch")

    if predicted.ndim != 2 or predicted.shape[1] != 19:
        raise ValueError("Expected Nx19 actions")

    if not (
        np.isfinite(recorded).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Non-finite actions")

    times = np.arange(len(predicted)) / FPS

    arms = {
        "Left": (0, 3),
        "Right": (7, 10),
    }

    results = {}

    for name, (p, q) in arms.items():
        rec_pos, rec_rot = motion_metrics(
            recorded, p, q
        )

        pred_pos, pred_rot = motion_metrics(
            predicted, p, q
        )

        results[name] = {
            "rec_pos": rec_pos,
            "rec_rot": rec_rot,
            "pred_pos": pred_pos,
            "pred_rot": pred_rot,
        }

    mask = (
        (times >= START_TIME)
        & (times <= END_TIME)
    )

    indices = np.where(mask)[0]

    rows = []

    print("\n===== 3.0 TO 5.0 SECOND WINDOW =====")

    for i in indices:
        row = {
            "frame": int(i),
            "time_s": float(times[i])
        }

        for name in arms:
            metrics = results[name]

            for key in metrics:
                row[f"{name}_{key}"] = (
                    float(metrics[key][i])
                )

        rec_base = recorded[i, 16:19]
        pred_base = predicted[i, 16:19]

        row["recorded_vx"] = float(rec_base[0])
        row["recorded_vy"] = float(rec_base[1])
        row["recorded_wz"] = float(rec_base[2])

        row["predicted_vx"] = float(pred_base[0])
        row["predicted_vy"] = float(pred_base[1])
        row["predicted_wz"] = float(pred_base[2])

        rows.append(row)

        print(
            f"\nt={times[i]:.2f}s, frame={i}"
        )

        for name in arms:
            m = results[name]

            print(
                f"  {name}: "
                f"position step recorded="
                f"{m['rec_pos'][i]:.4f}m, "
                f"predicted="
                f"{m['pred_pos'][i]:.4f}m"
            )

            print(
                f"  {name}: "
                f"rotation step recorded="
                f"{m['rec_rot'][i]:.2f}deg, "
                f"predicted="
                f"{m['pred_rot'][i]:.2f}deg"
            )

    # Save detailed numerical measurements.
    csv_path = OUTPUT / "critical_frames.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: Arm orientation changes.
    plt.figure(figsize=(10, 5))

    for name in arms:
        m = results[name]

        plt.plot(
            times[mask],
            m["rec_rot"][mask],
            label=f"{name} recorded"
        )

        plt.plot(
            times[mask],
            m["pred_rot"][mask],
            linestyle="--",
            label=f"{name} predicted"
        )

    plt.axvline(
        4.0, linestyle=":", label="4.0 s"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Consecutive target rotation (degrees)")
    plt.title("Recorded vs Predicted Orientation Changes")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "orientation_changes.png",
        dpi=180
    )
    plt.close()

    # Figure 2: Base velocity.
    plt.figure(figsize=(10, 5))

    for k, name in enumerate(("vx", "vy", "wz")):
        plt.plot(
            times[mask],
            recorded[mask, 16 + k],
            label=f"Recorded {name}"
        )

        plt.plot(
            times[mask],
            predicted[mask, 16 + k],
            linestyle="--",
            label=f"Predicted {name}"
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Base velocity command")
    plt.title("Recorded vs Predicted Base Commands")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "base_velocity_comparison.png",
        dpi=180
    )
    plt.close()

    # Global maximum transition comparison.
    print("\n===== GLOBAL MAXIMUM STEPS =====")

    for name in arms:
        m = results[name]

        for label, key in (
            ("Recorded position", "rec_pos"),
            ("Predicted position", "pred_pos"),
            ("Recorded rotation", "rec_rot"),
            ("Predicted rotation", "pred_rot")
        ):
            values = m[key]
            index = int(np.nanargmax(values))

            print(
                f"{name} {label}: "
                f"{values[index]:.4f} "
                f"at {times[index]:.2f}s"
            )

    print("\n===== FILES CREATED =====")
    print(csv_path)
    print(OUTPUT / "orientation_changes.png")
    print(OUTPUT / "base_velocity_comparison.png")

    print("\nSTEP 51 COMPLETE")
    print("No robot commands were executed.")


if __name__ == "__main__":
    main()
