
from pathlib import Path
import csv
import json

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent

REPO_ID = "rocochallenge2025/ecm2027_sim_data"

DOWNLOAD_DIR = (
    ROOT / "training_data" / "full_demonstration"
)

OUTPUT_DIR = ROOT / "evaluation" / "full_demonstration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reference action mapping from the legacy 20D
# Galbot demonstration format.
LEFT_GRIPPER_INDEX = 14
RIGHT_GRIPPER_INDEX = 15

EXPECTED_ACTION_DIM = 20
DEFAULT_FPS = 30.0
WINDOW_SECONDS = 30


def scalar(value):
    array = np.asarray(value)

    if array.size != 1:
        raise ValueError(
            f"Expected scalar, received shape {array.shape}"
        )

    return array.reshape(-1)[0].item()


def get_fps(metadata):
    fps = metadata.get("fps", DEFAULT_FPS)

    fps = float(fps)

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid dataset FPS")

    return fps


def to_action_array(values):
    actions = []

    for index, value in enumerate(values):
        action = np.asarray(
            value, dtype=np.float64
        ).reshape(-1)

        if action.size != EXPECTED_ACTION_DIM:
            raise ValueError(
                f"Row {index}: expected "
                f"{EXPECTED_ACTION_DIM} action values, "
                f"found {action.size}"
            )

        actions.append(action)

    result = np.stack(actions)

    if not np.isfinite(result).all():
        raise ValueError(
            "Actions contain NaN or infinity"
        )

    return result


def transition_ranges(indices):
    indices = np.asarray(indices, dtype=np.int64)

    if indices.size == 0:
        return []

    ranges = []
    start = int(indices[0])
    previous = start

    for current in indices[1:]:
        current = int(current)

        if current != previous + 1:
            ranges.append([start, previous])
            start = current

        previous = current

    ranges.append([start, previous])
    return ranges


def load_parquet_files(folder):
    files = sorted(folder.rglob("*.parquet"))

    data_files = [
        path for path in files
        if "data" in path.relative_to(folder).parts
    ]

    if not data_files:
        raise FileNotFoundError(
            "No action Parquet files found"
        )

    print("\n===== ACTION FILES =====")

    tables = []

    for path in data_files:
        print("Reading:", path.relative_to(folder))

        table = pq.read_table(path)

        if "action" not in table.column_names:
            raise ValueError(
                f"Missing action column in {path}"
            )

        columns = [
            name for name in (
                "action",
                "episode_index",
                "frame_index",
                "timestamp"
            )
            if name in table.column_names
        ]

        tables.append(
            table.select(columns).to_pydict()
        )

    actions = []
    frame_indices = []
    timestamps = []
    episode_indices = []

    offset = 0

    for table in tables:
        count = len(table["action"])

        actions.append(
            to_action_array(table["action"])
        )

        frames = table.get("frame_index")

        if frames is None:
            frames = list(range(offset, offset + count))

        frame_indices.extend(
            int(scalar(value)) for value in frames
        )

        ts = table.get("timestamp")

        if ts is None:
            ts = [np.nan] * count

        timestamps.extend(
            float(scalar(value)) for value in ts
        )

        episodes = table.get("episode_index")

        if episodes is None:
            episodes = [0] * count

        episode_indices.extend(
            int(scalar(value)) for value in episodes
        )

        offset += count

    return (
        np.concatenate(actions),
        np.asarray(frame_indices),
        np.asarray(timestamps),
        np.asarray(episode_indices)
    )


def audit_gripper(actions, column, name, fps):
    closed = actions[:, column] < 0

    transitions = np.flatnonzero(
        closed[1:] != closed[:-1]
    ) + 1

    closure_starts = np.flatnonzero(
        (~closed[:-1]) & closed[1:]
    ) + 1

    if closed[0]:
        closure_starts = np.r_[0, closure_starts]

    closed_ranges = transition_ranges(
        np.flatnonzero(closed)
    )

    print(f"\n===== {name.upper()} GRIPPER =====")

    print("Open frames:", int((~closed).sum()))
    print("Closed frames:", int(closed.sum()))
    print("Transitions:", len(transitions))
    print("Closure starts:", closure_starts.tolist())

    if len(closure_starts):
        print(
            "Closure times (s):",
            np.round(
                closure_starts / fps, 2
            ).tolist()
        )

    print(
        "Closed intervals (frames):",
        closed_ranges[:30]
    )

    return {
        "open_frames": int((~closed).sum()),
        "closed_frames": int(closed.sum()),
        "transition_frames": transitions.tolist(),
        "closure_start_frames": closure_starts.tolist(),
        "closed_ranges": closed_ranges
    }


def audit_base(actions):
    w1, w2, w3, w4 = actions[:, 16:20].T

    base = np.stack([
        (w1+w2+w3+w4)/4,
        (-w1+w2+w3-w4)/4,
        (-w1+w2-w3+w4)/4
    ], axis=1)

    planar = np.linalg.norm(
        base[:, :2], axis=1
    )

    stationary = (
        (planar < 0.03)
        & (np.abs(base[:, 2]) < 0.03)
    )

    print("\n===== BASE COVERAGE =====")
    print("Stationary frames:", int(stationary.sum()))
    print("Moving frames:", int((~stationary).sum()))
    print("Maximum planar command:", float(planar.max()))

    return base, stationary


def print_time_windows(
    actions, base, stationary, fps
):
    print("\n===== TIMELINE SUMMARY =====")

    window_size = max(
        1, int(WINDOW_SECONDS * fps)
    )

    rows = []

    for start in range(0, len(actions), window_size):
        end = min(
            start + window_size,
            len(actions)
        )

        left_closed = actions[
            start:end, LEFT_GRIPPER_INDEX
        ] < 0

        right_closed = actions[
            start:end, RIGHT_GRIPPER_INDEX
        ] < 0

        moving = ~stationary[start:end]

        row = {
            "start_s": round(start / fps, 2),
            "end_s": round(end / fps, 2),
            "frames": end - start,
            "left_closed_pct": round(
                100 * left_closed.mean(), 2
            ),
            "right_closed_pct": round(
                100 * right_closed.mean(), 2
            ),
            "base_moving_pct": round(
                100 * moving.mean(), 2
            ),
            "mean_planar_speed": round(
                float(
                    np.linalg.norm(
                        base[start:end, :2],
                        axis=1
                    ).mean()
                ), 5
            )
        }

        rows.append(row)

        print(
            f"{row['start_s']:6.1f}-"
            f"{row['end_s']:6.1f}s | "
            f"left closed={row['left_closed_pct']:6.1f}% | "
            f"right closed={row['right_closed_pct']:6.1f}% | "
            f"base moving={row['base_moving_pct']:6.1f}%"
        )

    csv_path = OUTPUT_DIR / "timeline_summary.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def main():
    print("===== ECM 2027 FULL DATASET AUDIT =====")
    print("Repository:", REPO_ID)

    print("\nDownloading action records and metadata only.")
    print("Videos and Roco archives are excluded.")

    snapshot_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DOWNLOAD_DIR),
        allow_patterns=[
            "meta/info.json",
            "data/*.parquet",
            "data/**/*.parquet"
        ]
    )

    snapshot_path = Path(snapshot_path)

    metadata_path = snapshot_path / "meta" / "info.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            "Dataset metadata not downloaded"
        )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    fps = get_fps(metadata)

    print("\n===== DATASET METADATA =====")
    print("Robot:", metadata.get("robot_type"))
    print("FPS:", fps)
    print("Published frames:", metadata.get("total_frames"))
    print("Published episodes:", metadata.get("total_episodes"))

    actions, frame_ids, timestamps, episodes = (
        load_parquet_files(snapshot_path)
    )

    print("\n===== LOADED ACTIONS =====")
    print("Actions shape:", actions.shape)
    print("Frame range:", frame_ids.min(), frame_ids.max())
    print(
        "Episode IDs:",
        np.unique(episodes).tolist()
    )
    print(
        "Approximate duration:",
        round(len(actions) / fps, 2),
        "seconds"
    )

    if len(np.unique(episodes)) != 1:
        raise RuntimeError(
            "Multiple episodes found. Analyze each "
            "episode independently before interpreting "
            "transitions or time windows."
        )

    order = np.argsort(frame_ids)

    actions = actions[order]
    frame_ids = frame_ids[order]
    timestamps = timestamps[order]
    episodes = episodes[order]

    if len(np.unique(frame_ids)) != len(frame_ids):
        raise RuntimeError(
            "Duplicate frame indices detected"
        )

    expected_frames = metadata.get("total_frames")

    if expected_frames is not None:
        if len(actions) != int(expected_frames):
            print(
                "WARNING: loaded action count differs "
                "from published metadata"
            )

    left = audit_gripper(
        actions,
        LEFT_GRIPPER_INDEX,
        "Left",
        fps
    )

    right = audit_gripper(
        actions,
        RIGHT_GRIPPER_INDEX,
        "Right",
        fps
    )

    base, stationary = audit_base(actions)

    csv_path = print_time_windows(
        actions, base, stationary, fps
    )

    npz_path = OUTPUT_DIR / "full_actions.npz"

    np.savez_compressed(
        npz_path,
        actions=actions.astype(np.float32),
        frame_ids=frame_ids,
        timestamps=timestamps,
        episode_indices=episodes,
        base=base.astype(np.float32)
    )

    report = {
        "source": REPO_ID,
        "fps": fps,
        "frames": len(actions),
        "duration_s": len(actions) / fps,
        "left_gripper": left,
        "right_gripper": right,
        "stationary_frames": int(
            stationary.sum()
        ),
        "moving_frames": int(
            (~stationary).sum()
        ),
    }

    report_path = OUTPUT_DIR / "full_action_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== FILES SAVED =====")
    print(npz_path)
    print(csv_path)
    print(report_path)

    print("\n===== NEXT DECISION =====")

    if (
        left["closed_frames"] > 0
        or right["closed_frames"] > 0
    ):
        print(
            "Gripper closure examples found."
        )
        print(
            "Next: extract synchronized camera frames "
            "around manipulation events."
        )
    else:
        print(
            "No negative gripper commands found."
        )
        print(
            "Next: inspect action encoding and seek "
            "additional grasp demonstrations."
        )

    print("\nNo training performed.")
    print("No model checkpoints modified.")
    print("No simulator actions executed.")
    print("\nSTEP 58 COMPLETE")


if __name__ == "__main__":
    main()
