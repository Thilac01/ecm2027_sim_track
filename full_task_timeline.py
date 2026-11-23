
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

video_path = Path(
    "dataset/videos/"
    "observation.images.first_person_camera_rgb/"
    "chunk-000/file-000.mp4"
)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = (total_frames - 1) / fps

# Sample the whole video at 10-second intervals,
# including the last available frame.
times = list(np.arange(0, duration, 10))
times.append(duration)

cols = 5
rows = int(np.ceil(len(times) / cols))

fig, axes = plt.subplots(
    rows, cols,
    figsize=(18, rows * 2.5),
    squeeze=False
)

for ax in axes.flat:
    ax.axis("off")

for i, time_s in enumerate(times):
    frame_id = min(
        round(time_s * fps),
        total_frames - 1
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    success, frame = cap.read()

    if not success:
        continue

    frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    ax = axes.flat[i]
    ax.imshow(frame)
    ax.set_title(
        f"{time_s:.1f}s | Frame {frame_id}",
        fontsize=9
    )

cap.release()

plt.suptitle(
    "ECM 2027 — Complete Demonstration Timeline",
    fontsize=17
)

plt.tight_layout()
plt.savefig(
    "full_task_timeline.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()

print(f"Duration: {duration:.2f} seconds")
print(f"Frames: {total_frames}")
print("Saved: full_task_timeline.png")
