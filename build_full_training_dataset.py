
from pathlib import Path
import json

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent

ACTION_PATH = (
    ROOT / "evaluation"
    / "full_demonstration"
    / "full_actions.npz"
)

VIDEO_ROOT = (
    ROOT / "training_data"
    / "full_demonstration"
    / "videos"
)

OUTPUT_DIR = (
    ROOT / "training_data"
    / "full_episode_5hz"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FPS = 30
TARGET_FPS = 5
STEP = SOURCE_FPS // TARGET_FPS

CAMERAS = {
    "first_person": (
        "observation.images.first_person_camera_rgb",
        (160, 120)
    ),
    "left_hand": (
        "observation.images.left_hand_camera_rgb",
        (112, 112)
    ),
    "right_hand": (
        "observation.images.right_hand_camera_rgb",
        (112, 112)
    ),
}


def open_camera(camera_key):
    path = (
        VIDEO_ROOT / camera_key
        / "chunk-000"
        / "file-000.mp4"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing camera video:\n{path}"
        )

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video:\n{path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if abs(fps - SOURCE_FPS) > 0.1:
        cap.release()
        raise RuntimeError(
            f"Unexpected FPS for {camera_key}: {fps}"
        )

    return cap


def extract_stream(cap, frame_ids, size):
    selected = set(
        int(i) for i in frame_ids
    )

    last_frame = int(frame_ids[-1])
    images = []

    for frame_index in range(last_frame + 1):
        if frame_index in selected:
            ok, bgr = cap.read()

            if not ok:
                raise RuntimeError(
                    f"Decode failure at frame {frame_index}"
                )

            rgb = cv2.cvtColor(
                bgr,
                cv2.COLOR_BGR2RGB
            )

            resized = cv2.resize(
                rgb,
                size,
                interpolation=cv2.INTER_AREA
            )

            images.append(resized)
        else:
            ok = cap.grab()

            if not ok:
                raise RuntimeError(
                    f"Frame skip failure at {frame_index}"
                )

        if frame_index > 0 and frame_index % 3000 == 0:
            print(
                f"  Processed source frame {frame_index}"
            )

    result = np.stack(
        images
    ).astype(np.uint8)

    if len(result) != len(frame_ids):
        raise RuntimeError(
            "Extracted image count mismatch"
        )

    return result


def main():
    print(
        "===== ECM 2027 FULL EPISODE "
        "TRAINING DATASET ====="
    )

    if SOURCE_FPS % TARGET_FPS != 0:
        raise ValueError(
            "Target FPS must divide source FPS"
        )

    with np.load(ACTION_PATH) as dataset:
        actions = dataset["actions"].copy()
        source_ids = dataset["frame_ids"].copy()

    if actions.ndim != 2 or actions.shape[1] != 20:
        raise ValueError(
            "Expected Nx20 action records"
        )

    if not np.isfinite(actions).all():
        raise ValueError(
            "Invalid action values"
        )

    expected_ids = np.arange(
        len(actions)
    )

    if not np.array_equal(
        source_ids, expected_ids
    ):
        raise RuntimeError(
            "Source action frames are not "
            "contiguous from zero"
        )

    selected_ids = np.arange(
        0,
        len(actions),
        STEP,
        dtype=np.int64
    )

    print("Source frames:", len(actions))
    print("Target FPS:", TARGET_FPS)
    print("Selected frames:", len(selected_ids))
    print(
        "Duration:",
        f"{len(actions)/SOURCE_FPS:.2f} s"
    )

    extracted = {}

    for name, (camera_key, size) in CAMERAS.items():
        print(f"\n===== {name.upper()} =====")

        cap = open_camera(camera_key)

        reported_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if (
            reported_count > 0
            and reported_count != len(actions)
        ):
            cap.release()
            raise RuntimeError(
                f"{name}: video/action frame "
                f"count mismatch: "
                f"{reported_count} vs {len(actions)}"
            )

        try:
            extracted[name] = extract_stream(
                cap,
                selected_ids,
                size
            )
        finally:
            cap.release()

        print(
            "Extracted shape:",
            extracted[name].shape
        )

    sampled_actions = actions[
        selected_ids
    ].astype(np.float32)

    right_closed = (
        sampled_actions[:, 15] < 0
    )

    left_closed = (
        sampled_actions[:, 14] < 0
    )

    print("\n===== GRIPPER COVERAGE =====")
    print(
        "Right closed samples:",
        int(right_closed.sum())
    )
    print(
        "Right open samples:",
        int((~right_closed).sum())
    )
    print(
        "Left closed samples:",
        int(left_closed.sum())
    )

    # This dataset is strictly regular at 5 Hz.
    # Do not concatenate separate event windows
    # into this continuous trajectory.
    output_path = (
        OUTPUT_DIR / "full_episode_dataset.npz"
    )

    np.savez_compressed(
        output_path,
        first_person_images=extracted["first_person"],
        left_hand_images=extracted["left_hand"],
        right_hand_images=extracted["right_hand"],
        actions=sampled_actions,
        frame_ids=selected_ids,
        time_s=selected_ids / SOURCE_FPS,
        source_fps=np.array(SOURCE_FPS),
        sample_fps=np.array(TARGET_FPS)
    )

    report = {
        "source_frames": len(actions),
        "sample_frames": len(selected_ids),
        "source_fps": SOURCE_FPS,
        "sample_fps": TARGET_FPS,
        "right_closed_samples": int(
            right_closed.sum()
        ),
        "right_open_samples": int(
            (~right_closed).sum()
        ),
        "left_closed_samples": int(
            left_closed.sum()
        ),
        "first_frame_id": int(
            selected_ids[0]
        ),
        "last_frame_id": int(
            selected_ids[-1]
        ),
        "camera_shapes": {
            name: list(array.shape)
            for name, array in extracted.items()
        },
        "note": (
            "Single-episode regular 5 Hz dataset. "
            "Camera/action alignment is based on "
            "matching published frame indices. "
            "Gripper states are commanded actions, "
            "not verified grasp success."
        )
    }

    report_path = (
        OUTPUT_DIR / "dataset_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== OUTPUTS =====")
    print("Dataset:", output_path)
    print("Report:", report_path)

    print("\n===== VALIDATION =====")

    with np.load(output_path) as check:
        count = len(check["frame_ids"])

        assert check["actions"].shape == (
            count, 20
        )

        for key in [
            "first_person_images",
            "left_hand_images",
            "right_hand_images"
        ]:
            assert len(check[key]) == count

        assert np.all(
            np.diff(check["frame_ids"]) == STEP
        )

    print("PASS: Camera/action sample counts")
    print("PASS: Regular temporal sampling")
    print("PASS: Saved dataset integrity")

    print("\nNo model weights modified.")
    print("No simulator actions executed.")
    print("\nSTEP 61 COMPLETE")


if __name__ == "__main__":
    main()
