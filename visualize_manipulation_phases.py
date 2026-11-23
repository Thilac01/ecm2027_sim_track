
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

phases = pd.read_csv("gripper_phases.csv")

video_path = Path(
    "dataset/videos/"
    "observation.images.first_person_camera_rgb/"
    "chunk-000/file-000.mp4"
)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open camera video.")

fig, axes = plt.subplots(
    len(phases), 3,
    figsize=(13, 3.5 * len(phases)),
    squeeze=False
)

for row, phase in phases.iterrows():

    start = int(phase["close_frame"])
    end = int(phase["open_frame"])
    middle = (start + end) // 2

    sample_frames = [start, middle, end]
    labels = ["START", "MIDDLE", "END"]

    for col, (frame_id, label) in enumerate(
        zip(sample_frames, labels)
    ):

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        success, frame = cap.read()

        ax = axes[row, col]

        if success:
            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )
            ax.imshow(frame)

        ax.set_title(
            f"Phase {row + 1}: {label}\n"
            f"Time: {frame_id / 30:.2f}s",
            fontsize=10
        )
        ax.axis("off")

cap.release()

plt.suptitle(
    "ECM 2027 — Robotic Manipulation Phase Analysis",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    "manipulation_phases.png",
    dpi=160,
    bbox_inches="tight"
)

plt.show()

print("Saved manipulation_phases.png")
