
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent

REPO_ID = "rocochallenge2025/ecm2027_sim_data"

DATA_PATH = (
    ROOT / "evaluation"
    / "full_demonstration" / "full_actions.npz"
)

VIDEO_DIR = (
    ROOT / "training_data" / "full_demonstration"
)

OUTPUT_DIR = (
    ROOT / "training_data" / "gripper_events"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FPS = 30.0
SAMPLE_FPS = 5.0

SECONDS_BEFORE = 2.0
SECONDS_AFTER = 2.0

# Dataset camera keys.
CAMERAS = {
    "first_person":
        "observation.images.first_person_camera_rgb",
    "left_hand":
        "observation.images.left_hand_camera_rgb",
    "right_hand":
        "observation.images.right_hand_camera_rgb",
}

# Resize images for small, CPU-friendly data.
SIZES = {
    "first_person": (160, 120),
    "left_hand": (112, 112),
    "right_hand": (112, 112),
}


def find_closure_events(actions):
    closed = actions[:, 15] < 0

    starts = np.flatnonzero(
        (~closed[:-1]) & closed[1:]
    ) + 1

    if closed[0]:
        starts = np.r_[0, starts]

    return starts.astype(np.int64)


def create_frame_selection(events, frame_count):
    step = int(round(SOURCE_FPS / SAMPLE_FPS))

    before = int(round(
        SECONDS_BEFORE * SOURCE_FPS
    ))

    after = int(round(
        SECONDS_AFTER * SOURCE_FPS
    ))

    selected = set()

    for event in events:
        # Anchor samples to the actual closure frame.
        # This includes the transition even when
        # it lies between ordinary 5 Hz samples.
        for offset in range(-before, after + 1, step):
            index = int(event + offset)

            if 0 <= index < frame_count:
                selected.add(index)

    return np.asarray(
        sorted(selected),
        dtype=np.int64
    )


def get_video_paths():
    paths = {}

    print("\n===== DOWNLOADING CAMERAS =====")

    for name, video_key in CAMERAS.items():
        filename = (
            f"videos/{video_key}/"
            "chunk-000/file-000.mp4"
        )

        print(f"\nCamera: {name}")

        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=str(VIDEO_DIR),
        )

        paths[name] = Path(path)

        print("Downloaded:", paths[name])

    return paths


def extract_camera(path, frame_ids, target_size):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {path}"
        )

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("Video FPS:", video_fps)
    print("Reported video frames:", frame_count)

    if abs(video_fps - SOURCE_FPS) > 0.1:
        cap.release()
        raise RuntimeError(
            "Video FPS differs from action FPS. "
            "Frame alignment needs review."
        )

    if frame_count > 0 and frame_ids[-1] >= frame_count:
        cap.release()
        raise RuntimeError(
            "Requested frame exceeds video length"
        )

    images = []

    try:
        for number, index in enumerate(frame_ids):
            # Video seeking uses frame indices.
            # Validate the reported cursor after read.
            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            ok, frame = cap.read()

            if not ok:
                raise RuntimeError(
                    f"Unable to decode frame {index}"
                )

            cursor = cap.get(
                cv2.CAP_PROP_POS_FRAMES
            )

            if (
                np.isfinite(cursor)
                and abs(cursor - (int(index) + 1)) > 1
            ):
                raise RuntimeError(
                    f"Video seek mismatch at frame {index}: "
                    f"decoder cursor={cursor}"
                )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            resized = cv2.resize(
                rgb,
                target_size,
                interpolation=cv2.INTER_AREA
            )

            images.append(resized)

            if (number + 1) % 25 == 0:
                print(
                    f"  Extracted {number+1}"
                    f"/{len(frame_ids)} images"
                )
    finally:
        cap.release()

    return np.stack(images).astype(np.uint8)


def save_preview(images, frame_ids, events):
    # Make one first-person preview for each
    # closure event, using the closest frame.
    print("\n===== SAVING EVENT PREVIEWS =====")

    preview_dir = OUTPUT_DIR / "previews"
    preview_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for event_number, event in enumerate(
        events, start=1
    ):
        index = int(
            np.argmin(
                np.abs(frame_ids - event)
            )
        )

        rgb = images[index]

        # Enlarge only for easier viewing.
        display = cv2.resize(
            rgb, (640, 480),
            interpolation=cv2.INTER_NEAREST
        )

        bgr = cv2.cvtColor(
            display,
            cv2.COLOR_RGB2BGR
        )

        path = (
            preview_dir /
            f"closure_{event_number:02d}.png"
        )

        cv2.imwrite(str(path), bgr)

        print(
            f"Event {event_number}: "
            f"frame {event}, "
            f"time={event/SOURCE_FPS:.2f}s"
        )


def main():
    print(
        "===== ECM 2027 GRIPPER EVENT EXTRACTION ====="
    )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing: {DATA_PATH}\n"
            "Run Step 58 first."
        )

    with np.load(DATA_PATH) as data:
        actions = data["actions"].copy()
        source_ids = data["frame_ids"].copy()

    if actions.ndim != 2 or actions.shape[1] != 20:
        raise ValueError("Expected Nx20 actions")

    if not np.isfinite(actions).all():
        raise ValueError("Actions contain invalid values")

    expected_ids = np.arange(len(actions))

    if not np.array_equal(
        source_ids, expected_ids
    ):
        raise ValueError(
            "Action frame indices are not contiguous "
            "from zero. Explicit video synchronization "
            "is required."
        )

    events = find_closure_events(actions)

    print("Total action frames:", len(actions))
    print("Detected closures:", len(events))
    print("Closure source frames:", events.tolist())

    if len(events) == 0:
        raise RuntimeError(
            "No gripper-closure events detected."
        )

    selection = create_frame_selection(
        events, len(actions)
    )

    print("Selected camera frames:", len(selection))
    print(
        "Sampled time range:",
        f"{selection[0]/SOURCE_FPS:.2f}",
        "to",
        f"{selection[-1]/SOURCE_FPS:.2f}",
        "seconds"
    )

    video_paths = get_video_paths()

    extracted = {}

    for name, path in video_paths.items():
        print(f"\n===== EXTRACTING {name.upper()} =====")

        extracted[name] = extract_camera(
            path,
            selection,
            SIZES[name]
        )

        print(
            "Output shape:",
            extracted[name].shape
        )

    selected_actions = actions[selection]

    # Each extracted image uses the same source
    # frame index as its action.
    if not all(
        len(values) == len(selected_actions)
        for values in extracted.values()
    ):
        raise RuntimeError(
            "Camera/action sample-count mismatch"
        )

    npz_path = (
        OUTPUT_DIR / "gripper_event_dataset.npz"
    )

    np.savez_compressed(
        npz_path,
        first_person_images=extracted["first_person"],
        left_hand_images=extracted["left_hand"],
        right_hand_images=extracted["right_hand"],
        actions=selected_actions.astype(np.float32),
        frame_ids=selection,
        time_s=selection / SOURCE_FPS,
        closure_events=events,
    )

    save_preview(
        extracted["first_person"],
        selection,
        events
    )

    # Event metadata.
    rows = []

    for i, event in enumerate(events, start=1):
        rows.append({
            "event": i,
            "source_frame": int(event),
            "time_s": round(
                event / SOURCE_FPS, 4
            ),
            "right_gripper_before": (
                float(actions[event-1, 15])
                if event > 0 else None
            ),
            "right_gripper_after": float(
                actions[event, 15]
            )
        })

    csv_path = OUTPUT_DIR / "closure_events.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    report = {
        "source": REPO_ID,
        "source_fps": SOURCE_FPS,
        "sample_fps": SAMPLE_FPS,
        "window_before_s": SECONDS_BEFORE,
        "window_after_s": SECONDS_AFTER,
        "closure_events": events.tolist(),
        "selected_frames": len(selection),
        "camera_shapes": {
            key: list(value.shape)
            for key, value in extracted.items()
        }
    }

    report_path = (
        OUTPUT_DIR / "extraction_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== OUTPUTS =====")
    print("Dataset:", npz_path)
    print("Events:", csv_path)
    print("Report:", report_path)
    print(
        "Previews:",
        OUTPUT_DIR / "previews"
    )

    print("\n===== FINAL STATUS =====")
    print("Action/image indices aligned by frame ID.")
    print(
        "Camera synchronization assumes published "
        "videos are frame-aligned with action records."
    )
    print(
        "Event labels indicate closure commands, "
        "not verified successful grasps."
    )
    print("No models modified.")
    print("No simulator actions executed.")
    print("\nSTEP 59 COMPLETE")


if __name__ == "__main__":
    main()
