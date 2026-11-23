
from pathlib import Path
import csv

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent

INPUT = (
    ROOT / "training_data"
    / "gripper_events"
    / "gripper_event_dataset.npz"
)

OUTPUT = (
    ROOT / "evaluation"
    / "gripper_visual_review"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FPS = 30.0

CAMERAS = [
    ("First-person", "first_person_images"),
    ("Left wrist", "left_hand_images"),
    ("Right wrist", "right_hand_images"),
]

# Relative inspection times in seconds.
OFFSETS = [-1.0, 0.0, 1.0]

PANEL_W = 320
PANEL_H = 240
HEADER_H = 42


def prepare_panel(rgb, title, subtitle):
    image = cv2.resize(
        rgb,
        (PANEL_W, PANEL_H),
        interpolation=cv2.INTER_LINEAR
    )

    image = cv2.cvtColor(
        image, cv2.COLOR_RGB2BGR
    )

    header = np.full(
        (HEADER_H, PANEL_W, 3),
        245,
        dtype=np.uint8
    )

    cv2.putText(
        header,
        title,
        (10, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (20, 20, 20),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        header,
        subtitle,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (70, 70, 70),
        1,
        cv2.LINE_AA
    )

    return np.vstack([header, image])


def nearest_sample(frame_ids, target_frame):
    index = int(
        np.argmin(
            np.abs(frame_ids - target_frame)
        )
    )

    return index


def make_event_sheet(
    event_number,
    event_frame,
    frames,
    images,
    actions
):
    rows = []
    frame_selection = []

    for camera_name, camera_key in CAMERAS:
        panels = []

        for offset in OFFSETS:
            target_frame = (
                int(event_frame)
                + int(round(offset * FPS))
            )

            index = nearest_sample(
                frames, target_frame
            )

            actual_frame = int(frames[index])

            # Require the selected frame to be
            # within one sample interval.
            if abs(actual_frame - target_frame) > 6:
                raise RuntimeError(
                    f"No nearby sample for event "
                    f"{event_number}, offset {offset}s"
                )

            image = images[camera_key][index]

            right_gripper = float(
                actions[index, 15]
            )

            state = (
                "CLOSE" if right_gripper < 0
                else "OPEN"
            )

            panel = prepare_panel(
                image,
                camera_name,
                f"t={actual_frame/FPS:.2f}s "
                f"| right={state}"
            )

            panels.append(panel)

            if camera_name == "First-person":
                frame_selection.append({
                    "offset_s": offset,
                    "frame": actual_frame,
                    "right_gripper": state
                })

        rows.append(np.hstack(panels))

    sheet = np.vstack(rows)

    # Top title area.
    title_height = 65

    title = np.full(
        (title_height, sheet.shape[1], 3),
        35,
        dtype=np.uint8
    )

    cv2.putText(
        title,
        f"ECM 2027 | Gripper event {event_number:02d}",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        title,
        f"Closure frame: {event_frame} "
        f"| time: {event_frame/FPS:.2f}s "
        f"| columns: BEFORE / CLOSURE / AFTER",
        (18, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    return np.vstack([title, sheet]), frame_selection


def main():
    print("===== ECM 2027 GRIPPER VISUAL REVIEW =====")

    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing extracted dataset:\n{INPUT}"
        )

    with np.load(INPUT) as data:
        frames = data["frame_ids"].copy()
        actions = data["actions"].copy()
        events = data["closure_events"].copy()

        images = {
            key: data[key].copy()
            for _, key in CAMERAS
        }

    if len(frames) != len(actions):
        raise ValueError(
            "Frame/action count mismatch"
        )

    if not np.all(np.diff(frames) > 0):
        raise ValueError(
            "Frame IDs must be strictly increasing"
        )

    for name, key in CAMERAS:
        if len(images[key]) != len(frames):
            raise ValueError(
                f"{name} image count mismatch"
            )

    print("Events:", len(events))
    print("Selected frames:", len(frames))

    overview_tiles = []
    annotations = []

    for number, event in enumerate(
        events, start=1
    ):
        event = int(event)

        sheet, selected = make_event_sheet(
            number,
            event,
            frames,
            images,
            actions
        )

        filename = (
            f"event_{number:02d}_review.png"
        )

        filepath = OUTPUT / filename

        if not cv2.imwrite(str(filepath), sheet):
            raise RuntimeError(
                f"Unable to save {filepath}"
            )

        print(
            f"Event {number:02d} | "
            f"frame={event} | "
            f"time={event/FPS:.2f}s | "
            f"saved={filename}"
        )

        tile = cv2.resize(
            sheet,
            (
                sheet.shape[1] // 2,
                sheet.shape[0] // 2
            ),
            interpolation=cv2.INTER_AREA
        )

        overview_tiles.append(tile)

        annotations.append({
            "event": number,
            "closure_frame": event,
            "closure_time_s": round(
                event / FPS, 4
            ),
            "review_image": filename,
            "object_visible": "not_reviewed",
            "gripper_contacts_object": "not_reviewed",
            "object_moves_with_gripper": "not_reviewed",
            "likely_task_phase": "not_reviewed",
            "notes": ""
        })

    # Eight event sheets as four rows of two.
    overview_rows = []

    for i in range(0, len(overview_tiles), 2):
        if i + 1 < len(overview_tiles):
            combined = np.hstack([
                overview_tiles[i],
                overview_tiles[i + 1]
            ])
        else:
            combined = overview_tiles[i]

        overview_rows.append(combined)

    overview = np.vstack(overview_rows)

    overview_path = (
        OUTPUT / "all_gripper_events_overview.png"
    )

    if not cv2.imwrite(
        str(overview_path), overview
    ):
        raise RuntimeError(
            "Unable to save overview image"
        )

    annotations_path = (
        OUTPUT / "event_review_template.csv"
    )

    with annotations_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(annotations[0])
        )

        writer.writeheader()
        writer.writerows(annotations)

    print("\n===== OUTPUTS =====")
    print("Overview:", overview_path)
    print("Event sheets:", len(events))
    print("Review template:", annotations_path)

    print("\n===== IMPORTANT =====")
    print(
        "Closure commands are not automatically "
        "successful grasp labels."
    )
    print(
        "Review each event before assigning "
        "task-phase labels."
    )
    print(
        "Frame-index alignment is checked; "
        "independent timestamp sync is not proven."
    )
    print("No model weights modified.")
    print("No simulator actions executed.")

    print("\nSTEP 60 COMPLETE")


if __name__ == "__main__":
    main()
