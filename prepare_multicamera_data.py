
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("dataset")
OUT = Path("training_data/multicamera_opening")
OUT.mkdir(parents=True, exist_ok=True)

CAMERAS = {
    "first_person": (
        "observation.images.first_person_camera_rgb",
        (160, 120)
    ),
    "left_hand": (
        "observation.images.left_hand_camera_rgb",
        (96, 96)
    ),
    "right_hand": (
        "observation.images.right_hand_camera_rgb",
        (96, 96)
    )
}

# Load actions
parquet_files = sorted(
    (ROOT / "data").rglob("*.parquet")
)

if not parquet_files:
    raise FileNotFoundError("No action files found")

actions = np.concatenate([
    np.asarray(
        pq.read_table(
            f, columns=["action"]
        ).column("action").to_pylist(),
        dtype=np.float32
    )
    for f in parquet_files
])

# Same frames as previous experiments
FPS = 30
SAMPLE_RATE = 5

frame_ids = np.arange(
    0,
    min(25 * FPS, len(actions)),
    FPS // SAMPLE_RATE,
    dtype=np.int64
)

dataset = {
    "frame_ids": frame_ids,
    "actions": actions[frame_ids]
}

for camera_name, (folder, size) in CAMERAS.items():

    video_path = (
        ROOT / "videos"
        / folder
        / "chunk-000"
        / "file-000.mp4"
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {video_path}"
        )

    count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if count < frame_ids[-1] + 1:
        raise ValueError(
            f"{camera_name}: insufficient video frames"
        )

    frames = []

    for frame_id in frame_ids:
        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_id)
        )

        success, image = cap.read()

        if not success:
            raise RuntimeError(
                f"{camera_name}: failed at frame {frame_id}"
            )

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image, size,
            interpolation=cv2.INTER_AREA
        )

        frames.append(image)

    cap.release()

    dataset[camera_name] = np.asarray(
        frames, dtype=np.uint8
    )

    print(
        camera_name,
        dataset[camera_name].shape
    )

np.savez_compressed(
    OUT / "multicamera_dataset.npz",
    **dataset
)

print("\n===== DATASET COMPLETE =====")

for key, value in dataset.items():
    print(key, value.shape)

print(
    "\nSaved:",
    OUT / "multicamera_dataset.npz"
)
