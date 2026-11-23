
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

videos = sorted(Path("dataset/videos").rglob("*.mp4"))

if not videos:
    raise FileNotFoundError("Download dataset/videos first.")

fig, axes = plt.subplots(
    len(videos), 4,
    figsize=(16, 4 * len(videos)),
    squeeze=False
)

for row, video in enumerate(videos):
    cap = cv2.VideoCapture(str(video))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\nCamera: {video.parent.name}")
    print(f"Frames: {total}, FPS: {fps}")

    sample_indices = [
        0,
        total // 3,
        2 * total // 3,
        max(total - 1, 0)
    ]

    for col, index in enumerate(sample_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )
            axes[row, col].imshow(frame)
        else:
            axes[row, col].text(
                0.5, 0.5, "Frame unavailable",
                ha="center", va="center"
            )

        axes[row, col].set_title(
            f"{video.parent.name}\nFrame {index}"
        )
        axes[row, col].axis("off")

    cap.release()

plt.tight_layout()
plt.savefig("camera_frames.png", dpi=150)
plt.show()
