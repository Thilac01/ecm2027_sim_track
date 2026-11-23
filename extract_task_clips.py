
from pathlib import Path
import cv2

video_path = Path(
    "dataset/videos/"
    "observation.images.first_person_camera_rgb/"
    "chunk-000/file-000.mp4"
)

output_dir = Path("task_clips")
output_dir.mkdir(exist_ok=True)

segments = {
    "01_initial_opening": (0, 25),
    "02_first_chamber_interaction": (30, 95),
    "03_repeated_lid_operation": (95, 120),
    "04_extended_manipulation": (215, 325),
    "05_final_operation": (335, 419),
}

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Save review clips at 10 FPS, preserving normal playback speed
out_fps = 10.0
step = max(1, round(fps / out_fps))

for name, (start_s, end_s) in segments.items():

    start_frame = max(0, round(start_s * fps))
    end_frame = min(total, round(end_s * fps))

    output_path = output_dir / f"{name}.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / step,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {output_path}")

    for frame_id in range(start_frame, end_frame, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        success, frame = cap.read()

        if success:
            writer.write(frame)

    writer.release()
    print("Saved:", output_path)

cap.release()
print("\nAll clips extracted successfully.")
