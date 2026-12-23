
from pathlib import Path
import copy
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from offline_policy_adapter import CNNLSTM


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    ROOT / "training_data"
    / "full_episode_5hz"
    / "full_episode_dataset.npz"
)

MODEL_PATH = (
    ROOT / "models"
    / "full_episode_lstm_v3.pt"
)

REPORT_PATH = (
    ROOT / "evaluation"
    / "full_episode_v3_report.json"
)

RESULTS_PATH = (
    ROOT / "evaluation"
    / "full_episode_v3_results.npz"
)

SEED = 42
SEQ = 4
EPOCHS = 25
BATCH_SIZE = 12
LR = 2e-4
PATIENCE = 7

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


# ==========================================
# LOAD FULL EPISODE
# ==========================================

print("===== ECM 2027 FULL-EPISODE V3 =====")

with np.load(DATA_PATH) as data:
    images = data["first_person_images"].copy()
    actions = data["actions"].astype(np.float32)
    frame_ids = data["frame_ids"].copy()

assert images.shape[1:] == (120, 160, 3)
assert actions.shape == (len(images), 20)
assert np.isfinite(actions).all()
assert np.all(np.diff(frame_ids) == 6)

N = len(actions)

TRAIN_END = int(N * 0.70)
VAL_END = int(N * 0.85)

# Prevent any image frame from being shared
# between adjacent chronological splits.
train_indices = np.arange(SEQ, TRAIN_END)
val_indices = np.arange(
    TRAIN_END + SEQ,
    VAL_END
)
test_indices = np.arange(
    VAL_END + SEQ,
    N
)


# ==========================================
# ACTION NORMALIZATION
# ==========================================

mean = actions[:TRAIN_END].mean(axis=0)
std = actions[:TRAIN_END].std(axis=0)

std = np.maximum(std, 0.05)

# Quaternions are directly supervised in
# their natural coordinates. This avoids
# awkward normalized-coordinate regression.
for start in (3, 10):
    mean[start:start+4] = 0.0
    std[start:start+4] = 1.0

# Dedicated gripper logits:
# positive output => OPEN
# negative output => CLOSE
mean[14:16] = 0.0
std[14:16] = 1.0

MEAN = torch.tensor(
    mean, dtype=torch.float32
).reshape(1, 20)

STD = torch.tensor(
    std, dtype=torch.float32
).reshape(1, 20)


# ==========================================
# DATASET
# ==========================================

class SequencePairs(Dataset):
    def __init__(self, selected):
        self.indices = np.asarray(
            selected, dtype=np.int64
        )

    def __len__(self):
        return len(self.indices)

    def get_window(self, end):
        start = end - SEQ + 1

        array = images[start:end+1]

        array = (
            array.astype(np.float32) / 255.0
        )

        return torch.from_numpy(
            array.transpose(0, 3, 1, 2).copy()
        )

    def __getitem__(self, index):
        i = int(self.indices[index])

        return (
            self.get_window(i-1),
            self.get_window(i),
            torch.from_numpy(actions[i-1].copy()),
            torch.from_numpy(actions[i].copy())
        )


train_set = SequencePairs(train_indices)
val_set = SequencePairs(val_indices)
test_set = SequencePairs(test_indices)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_set,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Device:", DEVICE)
print("Total samples:", N)
print("Training pairs:", len(train_set))
print("Validation pairs:", len(val_set))
print("Test pairs:", len(test_set))
print("Sequence length:", SEQ)


# ==========================================
# QUATERNION MATHEMATICS
# ==========================================

def normalize_quaternion(q):
    return F.normalize(
        q, dim=-1, eps=1e-8
    )


def rotation_loss(pred, target):
    pred = normalize_quaternion(pred)
    target = normalize_quaternion(target)

    dot = (pred * target).sum(dim=-1)

    return (1.0 - dot.square()).mean()


def norm_penalty(raw):
    lengths = torch.linalg.vector_norm(
        raw, dim=-1
    )

    return ((lengths - 1.0) ** 2).mean()


def temporal_loss(
    previous_pred,
    current_pred,
    previous_true,
    current_true
):
    previous_pred = normalize_quaternion(
        previous_pred
    )

    current_pred = normalize_quaternion(
        current_pred
    )

    previous_true = normalize_quaternion(
        previous_true
    )

    current_true = normalize_quaternion(
        current_true
    )

    # Compare predicted changes against the
    # actual demonstration's relative changes.
    # Sign-invariant dot-product formulation.
    pred_dot = torch.abs(
        (previous_pred * current_pred).sum(-1)
    )

    true_dot = torch.abs(
        (previous_true * current_true).sum(-1)
    )

    return F.smooth_l1_loss(
        pred_dot, true_dot
    )


# ==========================================
# BASE ACTION CONVERSION
# ==========================================

def native_base(a):
    w1, w2, w3, w4 = a[:, 16:20].unbind(-1)

    return torch.stack([
        (w1+w2+w3+w4)/4.0,
        (-w1+w2+w3-w4)/4.0,
        (-w1+w2-w3+w4)/4.0,
    ], dim=-1)


# ==========================================
# ROBOTICS-AWARE LOSS
# ==========================================

def loss_fn(z_prev, z_now, y_prev, y_now):
    pred_prev = z_prev * STD + MEAN
    pred_now = z_now * STD + MEAN

    left_pos = F.smooth_l1_loss(
        pred_now[:, 0:3] / 0.1,
        y_now[:, 0:3] / 0.1
    )

    right_pos = F.smooth_l1_loss(
        pred_now[:, 7:10] / 0.1,
        y_now[:, 7:10] / 0.1
    )

    left_rot = rotation_loss(
        pred_now[:, 3:7],
        y_now[:, 3:7]
    )

    right_rot = rotation_loss(
        pred_now[:, 10:14],
        y_now[:, 10:14]
    )

    norms = (
        norm_penalty(pred_now[:, 3:7])
        + norm_penalty(pred_now[:, 10:14])
        + 0.5 * norm_penalty(pred_prev[:, 3:7])
        + 0.5 * norm_penalty(pred_prev[:, 10:14])
    )

    temporal = (
        temporal_loss(
            pred_prev[:, 3:7],
            pred_now[:, 3:7],
            y_prev[:, 3:7],
            y_now[:, 3:7]
        )
        +
        temporal_loss(
            pred_prev[:, 10:14],
            pred_now[:, 10:14],
            y_prev[:, 10:14],
            y_now[:, 10:14]
        )
    )

    # This is a gripper-command classifier,
    # not a verified grasp-success predictor.
    grip_target = (
        y_now[:, 14:16] >= 0
    ).float()

    grip = F.binary_cross_entropy_with_logits(
        z_now[:, 14:16],
        grip_target
    )

    base_pred = native_base(pred_now)
    base_true = native_base(y_now)

    base_each = F.smooth_l1_loss(
        base_pred / 0.2,
        base_true / 0.2,
        reduction="none"
    ).mean(dim=-1)

    stationary = (
        torch.linalg.vector_norm(
            base_true[:, :2], dim=-1
        ) < 0.03
    ) & (torch.abs(base_true[:, 2]) < 0.03)

    base_weights = (
        1.0 + 2.0 * stationary.float()
    )

    base = (
        base_each * base_weights
    ).mean()

    wheel = F.smooth_l1_loss(
        pred_now[:, 16:20] / 0.2,
        y_now[:, 16:20] / 0.2
    )

    return (
        left_pos + right_pos
        + 1.5 * (left_rot + right_rot)
        + 0.5 * norms
        + 0.75 * temporal
        + 0.4 * grip
        + 0.5 * base
        + 0.1 * wheel
    )


# ==========================================
# MODEL AND TRAINING
# ==========================================

model = CNNLSTM().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)


def run_epoch(loader, training):
    model.train(training)

    total = 0.0
    count = 0

    for xp, xc, yp, yc in loader:
        xp = xp.to(DEVICE)
        xc = xc.to(DEVICE)
        yp = yp.to(DEVICE)
        yc = yc.to(DEVICE)

        with torch.set_grad_enabled(training):
            zp = model(xp)
            zc = model(xc)

            loss = loss_fn(
                zp, zc, yp, yc
            )

            if training:
                optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        total += loss.item() * len(xc)
        count += len(xc)

    return total / max(count, 1)


best_val = float("inf")
best_weights = None
bad_epochs = 0

print("\n===== TRAINING =====")

for epoch in range(1, EPOCHS + 1):
    train_loss = run_epoch(
        train_loader, True
    )

    val_loss = run_epoch(
        val_loader, False
    )

    if val_loss < best_val - 1e-6:
        best_val = val_loss
        best_weights = copy.deepcopy(
            model.state_dict()
        )
        bad_epochs = 0
    else:
        bad_epochs += 1

    print(
        f"Epoch {epoch:02d} | "
        f"Train={train_loss:.5f} | "
        f"Val={val_loss:.5f} | "
        f"Best={best_val:.5f}",
        flush=True
    )

    if bad_epochs >= PATIENCE:
        print("Early stopping triggered")
        break

model.load_state_dict(best_weights)
model.eval()


# ==========================================
# TEST EVALUATION
# ==========================================

predictions = []
ground_truth = []

with torch.no_grad():
    for xp, xc, yp, yc in test_loader:
        z = model(xc)

        raw = (
            z * STD + MEAN
        ).cpu().numpy()

        # Convert classifier logits to
        # actual open/close action commands.
        raw[:, 14:16] = np.where(
            z[:, 14:16].cpu().numpy() >= 0,
            1.0, -1.0
        )

        predictions.append(raw)
        ground_truth.append(yc.numpy())

pred = np.concatenate(predictions)
truth = np.concatenate(ground_truth)


def rotation_error(p, y, start):
    qp = p[:, start:start+4].astype(np.float64)
    qt = y[:, start:start+4].astype(np.float64)

    qp /= np.maximum(
        np.linalg.norm(qp, axis=1, keepdims=True),
        1e-8
    )

    qt /= np.maximum(
        np.linalg.norm(qt, axis=1, keepdims=True),
        1e-8
    )

    dots = np.clip(
        np.abs(np.sum(qp * qt, axis=1)),
        0.0, 1.0
    )

    return np.degrees(
        2.0 * np.arccos(dots)
    )


def position_error(p, y, start):
    return np.linalg.norm(
        p[:, start:start+3]
        - y[:, start:start+3],
        axis=1
    )


left_pos = position_error(pred, truth, 0)
right_pos = position_error(pred, truth, 7)

left_rot = rotation_error(pred, truth, 3)
right_rot = rotation_error(pred, truth, 10)

left_norm = np.linalg.norm(
    pred[:, 3:7], axis=1
)

right_norm = np.linalg.norm(
    pred[:, 10:14], axis=1
)

gripper_truth_open = truth[:, 15] >= 0
gripper_pred_open = pred[:, 15] >= 0

right_accuracy = float(
    np.mean(
        gripper_truth_open == gripper_pred_open
    )
)

baseline_accuracy = float(
    max(
        gripper_truth_open.mean(),
        1.0 - gripper_truth_open.mean()
    )
)

print("\n===== HELD-OUT TEST RESULTS =====")
print("Test samples:", len(pred))
print(
    "Left position error:",
    f"{left_pos.mean():.4f} m"
)
print(
    "Right position error:",
    f"{right_pos.mean():.4f} m"
)
print(
    "Left rotation error:",
    f"{left_rot.mean():.3f} deg"
)
print(
    "Right rotation error:",
    f"{right_rot.mean():.3f} deg"
)
print(
    "Minimum left raw quaternion norm:",
    f"{left_norm.min():.4f}"
)
print(
    "Minimum right raw quaternion norm:",
    f"{right_norm.min():.4f}"
)
print(
    "Right-gripper accuracy:",
    f"{100*right_accuracy:.2f}%"
)
print(
    "Majority-class baseline accuracy:",
    f"{100*baseline_accuracy:.2f}%"
)
print(
    "Test right-gripper open samples:",
    int(gripper_truth_open.sum())
)
print(
    "Test right-gripper closed samples:",
    int((~gripper_truth_open).sum())
)

if np.unique(gripper_truth_open).size < 2:
    print(
        "WARNING: Test period has only one "
        "gripper class; accuracy alone is "
        "not an adequate evaluation."
    )


# ==========================================
# STARTUP DIAGNOSTIC
# ==========================================

first_image = (
    torch.from_numpy(
        images[0].astype(np.float32)
        .transpose(2, 0, 1).copy()
    ) / 255.0
)

first_sequence = (
    first_image.unsqueeze(0)
    .repeat(SEQ, 1, 1, 1)
    .unsqueeze(0)
)

with torch.no_grad():
    startup_z = model(first_sequence)

    startup = (
        startup_z * STD + MEAN
    ).cpu().numpy()

startup_base = native_base(
    torch.from_numpy(startup)
).numpy()[0]

startup_speed = float(
    np.linalg.norm(startup_base[:2])
)

print("\n===== STARTUP DIAGNOSTIC =====")
print(
    "Recorded initial base: [0. 0. 0.]"
)
print(
    "Predicted initial base:",
    np.round(startup_base, 5)
)
print(
    "Predicted planar speed:",
    f"{startup_speed:.5f} m/s"
)


# ==========================================
# SAVE CHECKPOINT
# ==========================================

MODEL_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

REPORT_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": MEAN.reshape(-1),
    "action_std": STD.reshape(-1),
    "sequence_length": SEQ,
    "training_objective": "full_episode_v3",
    "gripper_encoding": (
        "positive_open_negative_close"
    ),
    "training_fps": 5,
    "best_validation_loss": best_val
}, MODEL_PATH)

np.savez_compressed(
    RESULTS_PATH,
    predictions=pred,
    ground_truth=truth,
    test_frame_ids=frame_ids[test_indices]
)

report = {
    "total_frames": N,
    "training_pairs": len(train_set),
    "validation_pairs": len(val_set),
    "test_pairs": len(test_set),
    "best_validation_loss": best_val,
    "left_position_error_m": float(left_pos.mean()),
    "right_position_error_m": float(right_pos.mean()),
    "left_rotation_error_deg": float(left_rot.mean()),
    "right_rotation_error_deg": float(right_rot.mean()),
    "left_min_quaternion_norm": float(left_norm.min()),
    "right_min_quaternion_norm": float(right_norm.min()),
    "right_gripper_accuracy": right_accuracy,
    "majority_class_gripper_baseline": baseline_accuracy,
    "startup_base_speed": startup_speed,
    "notes": [
        "Single demonstration episode",
        "Chronological split with excluded boundary windows",
        "First-person camera only",
        "No independent simulator generalization established",
        "No live robot execution authorized"
    ]
}

REPORT_PATH.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n===== SAVED OUTPUTS =====")
print("Model:", MODEL_PATH)
print("Evaluation:", RESULTS_PATH)
print("Report:", REPORT_PATH)

print("\nOriginal V1/V2 models unchanged.")
print("V3 not approved for simulator execution.")
print("No simulator actions executed.")
print("\nSTEP 62 COMPLETE")
