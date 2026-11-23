
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("dataset")
OUT = Path("training_data/open_chamber")
OUT.mkdir(parents=True, exist_ok=True)

video_path = (
    ROOT / "videos"
    / "observation.images.first_person_camera_rgb"
    / "chunk-000/file-000.mp4"
)

files = sorted((ROOT / "data").rglob("*.parquet"))

if not files:
    raise FileNotFoundError("No Parquet files found")

actions = np.concatenate([
    np.asarray(
        pq.read_table(f, columns=["action"])
        .column("action").to_pylist(),
        dtype=np.float32
    )
    for f in files
])

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
sample_rate = 5
step = round(fps / sample_rate)

images = []
labels = []
frame_ids = []

start_frame = 0
end_frame = min(round(25 * fps), len(actions))

for frame_id in range(start_frame, end_frame, step):

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()

    if not ok:
        continue

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (160, 120))

    images.append(frame)
    labels.append(actions[frame_id])
    frame_ids.append(frame_id)

cap.release()

images = np.asarray(images, dtype=np.uint8)
labels = np.asarray(labels, dtype=np.float32)
frame_ids = np.asarray(frame_ids, dtype=np.int64)

assert len(images) == len(labels) == len(frame_ids)

np.savez_compressed(
    OUT / "opening_dataset.npz",
    images=images,
    actions=labels,
    frame_ids=frame_ids
)

print("===== TRAINING DATASET =====")
print("Images:", images.shape)
print("Actions:", labels.shape)
print("Frames:", frame_ids.shape)
print("Saved:", OUT / "opening_dataset.npz")
