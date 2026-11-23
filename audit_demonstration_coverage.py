
from pathlib import Path
import json
import numpy as np


ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    ROOT / "training_data"
    / "open_chamber"
    / "opening_dataset.npz"
)

OUTPUT_PATH = (
    ROOT / "evaluation"
    / "demonstration_coverage_report.json"
)

FPS = 5.0

SEARCH_DIRS = [
    ROOT / "training_data",
    ROOT / "data",
    ROOT / "datasets",
    ROOT / "downloads",
]

EXTENSIONS = {
    ".npz", ".parquet", ".arrow",
    ".h5", ".hdf5", ".mp4"
}


def contiguous_ranges(indices):
    if len(indices) == 0:
        return []

    ranges = []
    start = int(indices[0])
    previous = start

    for index in indices[1:]:
        index = int(index)

        if index != previous + 1:
            ranges.append([start, previous])
            start = index

        previous = index

    ranges.append([start, previous])
    return ranges


def inspect_actions(actions):
    if actions.ndim != 2:
        raise ValueError("Actions must be 2D")

    if actions.shape[1] not in (19, 20):
        raise ValueError("Expected 19D or 20D actions")

    if not np.isfinite(actions).all():
        raise ValueError("Actions contain non-finite values")

    print("\n===== GRIPPER COVERAGE =====")

    grippers = {}

    for name, column in [
        ("left", 14),
        ("right", 15)
    ]:
        values = actions[:, column]
        closed = values < 0

        transitions = np.flatnonzero(
            closed[1:] != closed[:-1]
        ) + 1

        closure_starts = np.flatnonzero(
            (~closed[:-1]) & closed[1:]
        ) + 1

        if closed[0]:
            closure_starts = np.r_[0, closure_starts]

        print(f"\n{name.upper()} GRIPPER")
        print("Open samples:", int((~closed).sum()))
        print("Closed samples:", int(closed.sum()))
        print("State transitions:", len(transitions))
        print("Closure starts:", closure_starts.tolist())

        grippers[name] = {
            "open_samples": int((~closed).sum()),
            "closed_samples": int(closed.sum()),
            "state_transitions": transitions.tolist(),
            "closure_starts": closure_starts.tolist(),
        }

    print("\n===== BASE-MOTION COVERAGE =====")

    if actions.shape[1] == 20:
        w1, w2, w3, w4 = actions[:, 16:20].T

        base = np.stack([
            (w1 + w2 + w3 + w4) / 4,
            (-w1 + w2 + w3 - w4) / 4,
            (-w1 + w2 - w3 + w4) / 4,
        ], axis=1)
    else:
        base = actions[:, 16:19]

    planar_speed = np.linalg.norm(
        base[:, :2], axis=1
    )

    stationary = (
        (planar_speed < 0.03)
        & (np.abs(base[:, 2]) < 0.03)
    )

    moving_indices = np.flatnonzero(~stationary)

    print("Stationary samples:", int(stationary.sum()))
    print("Moving samples:", len(moving_indices))
    print("Maximum planar command:", float(planar_speed.max()))
    print("First base command:", base[0].tolist())

    print(
        "Moving intervals (sample indices):",
        contiguous_ranges(moving_indices)
    )

    print("\n===== ARM MOTION COVERAGE =====")

    arm_results = {}

    for name, start in [
        ("left", 0),
        ("right", 7)
    ]:
        pos = actions[:, start:start+3]

        steps = np.linalg.norm(
            np.diff(pos, axis=0),
            axis=1
        )

        movement = float(steps.sum())

        print(f"\n{name.upper()} ARM")
        print("Total target-position path:", round(movement, 4), "m")
        print(
            "Maximum consecutive target step:",
            round(float(steps.max()), 4), "m"
        )

        arm_results[name] = {
            "target_path_length_m": movement,
            "maximum_target_step_m": float(steps.max()),
        }

    return {
        "grippers": grippers,
        "base": {
            "stationary_samples": int(stationary.sum()),
            "moving_samples": int((~stationary).sum()),
            "maximum_planar_command": float(
                planar_speed.max()
            ),
            "moving_intervals": contiguous_ranges(
                moving_indices
            ),
        },
        "arms": arm_results,
    }


def find_local_assets():
    print("\n===== LOCAL DATASET FILE DISCOVERY =====")

    files = []
    seen = set()

    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue

        for path in directory.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in EXTENSIONS:
                continue

            resolved = str(path.resolve())

            if resolved in seen:
                continue

            seen.add(resolved)

            relative = str(path.relative_to(ROOT))
            size_mb = path.stat().st_size / (1024 ** 2)

            print(f"{relative} | {size_mb:.2f} MB")

            files.append({
                "path": relative,
                "size_mb": round(size_mb, 3),
                "extension": path.suffix.lower(),
            })

    if not files:
        print("No supported local dataset files found.")

    return files


def main():
    print("===== ECM 2027 DEMONSTRATION COVERAGE AUDIT =====")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    with np.load(DATA_PATH) as dataset:
        print("\n===== CURRENT TRAINING DATA =====")

        for key in dataset.files:
            array = dataset[key]
            print(
                f"{key}: shape={array.shape}, "
                f"dtype={array.dtype}"
            )

        actions = dataset["actions"].copy()

        frame_ids = (
            dataset["frame_ids"].copy()
            if "frame_ids" in dataset.files
            else np.arange(len(actions))
        )

    print("\nSamples:", len(actions))
    print(
        "Approximate sampled duration:",
        round(len(actions) / FPS, 2),
        "seconds"
    )

    print(
        "First and last source frame:",
        frame_ids[0],
        frame_ids[-1]
    )

    coverage = inspect_actions(actions)
    assets = find_local_assets()

    report = {
        "sample_count": len(actions),
        "sample_rate_hz": FPS,
        "first_frame_id": int(frame_ids[0]),
        "last_frame_id": int(frame_ids[-1]),
        "coverage": coverage,
        "local_assets": assets,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== RECOMMENDATION =====")

    no_closures = all(
        item["closed_samples"] == 0
        for item in coverage["grippers"].values()
    )

    if no_closures:
        print(
            "Current dataset has no gripper-closure labels."
        )
        print(
            "Additional manipulation data is required."
        )

    if not any(
        item["extension"] in (".parquet", ".arrow", ".h5", ".hdf5")
        for item in assets
    ):
        print(
            "No larger structured demonstration "
            "dataset was detected locally."
        )
        print(
            "Next: locate/download the full "
            "ECM 2027 demonstration data."
        )

    print("\nSaved report:", OUTPUT_PATH)
    print("No models modified.")
    print("No simulator commands executed.")
    print("\nSTEP 57 COMPLETE")


if __name__ == "__main__":
    main()
