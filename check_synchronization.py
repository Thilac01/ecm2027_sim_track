
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

video_files = sorted(Path("dataset/videos").rglob("*.mp4"))
data_files = sorted(Path("dataset/data").rglob("*.parquet"))

if not video_files or not data_files:
    raise FileNotFoundError("Video or Parquet files missing")

tables = [pq.read_table(f) for f in data_files]
actions = np.concatenate([
    np.asarray(t.column("action").to_pylist(), dtype=np.float32)
    for t in tables
])

print("ACTION FRAMES:", len(actions))
print("ACTION DIMENSIONS:", actions.shape[1])

for video in video_files:
    cap = cv2.VideoCapture(str(video))

    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print("\nCAMERA:", video)
    print("Frames:", count)
    print("FPS:", fps)
    print("Frame count matches:", count == len(actions))

    previous = None
    differences = []

    # Sample frame pairs across the video
    for index in range(0, count - 1, 150):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok1, frame1 = cap.read()
        ok2, frame2 = cap.read()

        if ok1 and ok2:
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

            difference = np.mean(
                np.abs(
                    gray1.astype(np.float32)
                    - gray2.astype(np.float32)
                )
            )
            differences.append(difference)

    cap.release()

    if differences:
        print("Mean consecutive-frame pixel difference:",
              round(float(np.mean(differences)), 4))
        print("Max sampled pixel difference:",
              round(float(np.max(differences)), 4))

print("\nParquet columns:")
print(tables[0].column_names)

print("\nSynchronization inspection finished.")
