
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / "models/full_episode_lstm_v3.pt"
DATA = (
    ROOT / "training_data/full_episode_5hz/"
    "full_episode_dataset.npz"
)

OUTPUT = ROOT / "evaluation/milestone_b"
OUTPUT.mkdir(parents=True, exist_ok=True)

def git_output(*args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()

def main():
    print("===== ECM 2027 MILESTONE B PREFLIGHT =====")

    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)

    if not DATA.is_file():
        raise FileNotFoundError(DATA)

    checkpoint = torch.load(
        MODEL,
        map_location="cpu",
        weights_only=True,
    )

    mean = torch.as_tensor(
        checkpoint["action_mean"]
    ).reshape(-1)

    std = torch.as_tensor(
        checkpoint["action_std"]
    ).reshape(-1)

    checks = {
        "20D action normalization": (
            mean.numel() == 20 and std.numel() == 20
        ),
        "sequence length 4": (
            int(checkpoint["sequence_length"]) == 4
        ),
        "V3 objective": (
            checkpoint.get("training_objective")
            == "full_episode_v3"
        ),
        "gripper encoding": (
            checkpoint.get("gripper_encoding")
            == "positive_open_negative_close"
        ),
        "gripper logits unscaled": (
            torch.allclose(
                mean[14:16], torch.zeros(2)
            )
            and torch.allclose(
                std[14:16], torch.ones(2)
            )
        ),
        "normalization finite": (
            bool(torch.isfinite(mean).all())
            and bool(torch.isfinite(std).all())
        ),
        "positive normalization scales": (
            bool((std > 0).all())
        ),
    }

    with np.load(DATA) as dataset:
        images = dataset["first_person_images"]
        actions = dataset["actions"]
        frame_ids = dataset["frame_ids"]

        checks["image format"] = (
            images.shape[1:] == (120, 160, 3)
            and images.dtype == np.uint8
        )

        checks["demonstration 20D"] = (
            actions.ndim == 2
            and actions.shape[1] == 20
        )

        checks["5 Hz sample spacing"] = bool(
            np.all(np.diff(frame_ids) == 6)
        )

        frame_count = len(frame_ids)

    print("\n===== CHECKPOINT CONTRACT =====")

    for name, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'}: {name}"
        )

    print("\n===== REPOSITORY =====")

    commit = git_output("rev-parse", "HEAD")
    branch = git_output(
        "rev-parse", "--abbrev-ref", "HEAD"
    )
    remote = git_output(
        "remote", "get-url", "origin"
    )

    print("Commit:", commit)
    print("Branch:", branch)
    print("Remote:", remote)

    print("\n===== FRAME CONVENTIONS =====")
    print("Actions: absolute poses in robot-root frame")
    print("Quaternions: XYZW")
    print("Observation EEF positions: environment-local")
    print("Observation EEF orientations: world-frame")
    print("Base velocity: robot-body frame")

    report = {
        "repository_commit": commit,
        "repository_branch": branch,
        "repository_remote": remote,
        "checkpoint_sha256": sha256(MODEL),
        "checkpoint_path": str(MODEL),
        "training_samples": frame_count,
        "checks": checks,
        "action_dimension": 19,
        "prediction_dimension": 20,
        "documented_arm_action_frame": "robot_root",
        "documented_eef_position_frame": "environment_local",
        "documented_eef_orientation_frame": "world",
        "quaternion_order": "xyzw",
        "simulator_rollout_verified": False,
        "dataset_action_frame_verified": False,
        "robot_root_pose_observed": False,
        "collision_safety_verified": False,
    }

    path = OUTPUT / "deployment_contract.json"

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== RESULT =====")
    print("Passed:", sum(checks.values()))
    print("Total:", len(checks))
    print("Report:", path)

    if not all(checks.values()):
        raise SystemExit(
            "FAILED: Fix checkpoint contract issues."
        )

    print("\nPASS: Static deployment contract")
    print("Simulator tracking remains unverified.")
    print("No robot actions executed.")
    print("MILESTONE B LOCAL PREFLIGHT COMPLETE")

if __name__ == "__main__":
    main()