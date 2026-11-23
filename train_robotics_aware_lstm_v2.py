
from pathlib import Path
import copy
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from offline_policy_adapter import CNNLSTM


# ============================================
# CONFIGURATION
# ============================================

SEED = 42
EPOCHS = 50
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 12

DATA_PATH = Path(
    "training_data/open_chamber/opening_dataset.npz"
)

BASELINE_PATH = Path(
    "models/robotics_aware_lstm.pt"
)

MODEL_PATH = Path(
    "models/robotics_aware_lstm_v2.pt"
)

RESULTS_PATH = Path(
    "evaluation/robotics_aware_lstm_v2_results.npz"
)

REPORT_PATH = Path(
    "evaluation/robotics_aware_lstm_v2_report.json"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

DEVICE = torch.device("cpu")


# ============================================
# LOAD EXISTING DATA AND CHECKPOINT
# ============================================

with np.load(DATA_PATH) as dataset:
    images = dataset["images"].astype(np.float32) / 255.0
    actions = dataset["actions"].astype(np.float32)
    frame_ids = dataset["frame_ids"].copy()

images = images.transpose(0, 3, 1, 2).copy()

checkpoint = torch.load(
    BASELINE_PATH,
    map_location="cpu",
    weights_only=True
)

MEAN = torch.as_tensor(
    checkpoint["action_mean"],
    dtype=torch.float32,
    device=DEVICE
).reshape(1, 20)

STD = torch.as_tensor(
    checkpoint["action_std"],
    dtype=torch.float32,
    device=DEVICE
).reshape(1, 20)

SEQ = int(checkpoint["sequence_length"])

assert SEQ == 4
assert actions.shape[1] == 20
assert len(images) == len(actions) == len(frame_ids)
assert np.isfinite(actions).all()

N = len(actions)
TRAIN_END = int(N * 0.70)
VAL_END = int(N * 0.85)


# ============================================
# CONSECUTIVE TRAINING PAIRS
# ============================================

def make_pairs(start, end):
    xs_previous = []
    xs_current = []

    ys_previous = []
    ys_current = []

    ids = []

    # Need a full sequence for both current
    # and previous predictions.
    for i in range(max(start, SEQ), end):

        xp = images[i-SEQ:i]
        xc = images[i-SEQ+1:i+1]

        xs_previous.append(xp)
        xs_current.append(xc)

        ys_previous.append(actions[i-1])
        ys_current.append(actions[i])

        ids.append(frame_ids[i])

    return TensorDataset(
        torch.from_numpy(np.stack(xs_previous)),
        torch.from_numpy(np.stack(xs_current)),
        torch.from_numpy(np.stack(ys_previous)),
        torch.from_numpy(np.stack(ys_current))
    ), np.asarray(ids)


train_data, train_ids = make_pairs(
    SEQ, TRAIN_END
)

val_data, val_ids = make_pairs(
    TRAIN_END, VAL_END
)

test_data, test_ids = make_pairs(
    VAL_END, N
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================
# QUATERNION FUNCTIONS
# ============================================

def unit_quaternion(q):
    return F.normalize(q, p=2, dim=-1, eps=1e-8)


def quaternion_multiply(a, b):
    x1, y1, z1, w1 = a.unbind(dim=-1)
    x2, y2, z2, w2 = b.unbind(dim=-1)

    return torch.stack([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dim=-1)


def quaternion_conjugate(q):
    return torch.cat(
        [-q[..., :3], q[..., 3:4]],
        dim=-1
    )


def rotation_loss(pred, target):
    p = unit_quaternion(pred)
    t = unit_quaternion(target)

    dot = torch.sum(p * t, dim=-1)

    return (1.0 - dot.square()).mean()


def norm_loss(raw_q):
    norm = torch.linalg.vector_norm(
        raw_q, dim=-1
    )

    return ((norm - 1.0) ** 2).mean()


def temporal_rotation_loss(
    previous_pred,
    current_pred,
    previous_target,
    current_target
):
    qp = unit_quaternion(previous_pred)
    qc = unit_quaternion(current_pred)

    tp = unit_quaternion(previous_target)
    tc = unit_quaternion(current_target)

    predicted_delta = quaternion_multiply(
        quaternion_conjugate(qp),
        qc
    )

    target_delta = quaternion_multiply(
        quaternion_conjugate(tp),
        tc
    )

    return rotation_loss(
        predicted_delta,
        target_delta
    )


def legacy_to_base(actions20):
    w1, w2, w3, w4 = (
        actions20[:, 16:20].unbind(dim=-1)
    )

    return torch.stack([
        (w1 + w2 + w3 + w4) / 4.0,
        (-w1 + w2 + w3 - w4) / 4.0,
        (-w1 + w2 - w3 + w4) / 4.0
    ], dim=-1)


# ============================================
# ROBOTICS-AWARE V2 LOSS
# ============================================

def calculate_loss(
    z_previous,
    z_current,
    y_previous,
    y_current
):
    p_previous = z_previous * STD + MEAN
    p_current = z_current * STD + MEAN

    # Arm position losses.
    position_loss = (
        F.smooth_l1_loss(
            p_current[:, 0:3] / 0.1,
            y_current[:, 0:3] / 0.1
        )
        +
        F.smooth_l1_loss(
            p_current[:, 7:10] / 0.1,
            y_current[:, 7:10] / 0.1
        )
    )

    # Orientation accuracy.
    orientation_loss = (
        rotation_loss(
            p_current[:, 3:7],
            y_current[:, 3:7]
        )
        +
        rotation_loss(
            p_current[:, 10:14],
            y_current[:, 10:14]
        )
    )

    # Encourage unit-length raw quaternions.
    quaternion_norm_loss = (
        norm_loss(p_current[:, 3:7])
        +
        norm_loss(p_current[:, 10:14])
        +
        0.5 * norm_loss(p_previous[:, 3:7])
        +
        0.5 * norm_loss(p_previous[:, 10:14])
    )

    # Supervise rotation changes using actual
    # changes in the recorded demonstration.
    temporal_loss = (
        temporal_rotation_loss(
            p_previous[:, 3:7],
            p_current[:, 3:7],
            y_previous[:, 3:7],
            y_current[:, 3:7]
        )
        +
        temporal_rotation_loss(
            p_previous[:, 10:14],
            p_current[:, 10:14],
            y_previous[:, 10:14],
            y_current[:, 10:14]
        )
    )

    # Gripper classification.
    # +1 = open, -1 = close.
    gripper_targets = (
        y_current[:, 14:16] >= 0
    ).float()

    gripper_loss = F.binary_cross_entropy_with_logits(
        z_current[:, 14:16],
        gripper_targets
    )

    # Supervise actual native base velocities,
    # not only four legacy wheel channels.
    predicted_base = legacy_to_base(p_current)
    target_base = legacy_to_base(y_current)

    base_error = F.smooth_l1_loss(
        predicted_base / 0.2,
        target_base / 0.2,
        reduction="none"
    ).mean(dim=-1)

    # Give additional attention to stationary
    # demonstration samples.
    target_planar_speed = torch.linalg.vector_norm(
        target_base[:, :2],
        dim=-1
    )

    stationary = (
        target_planar_speed < 0.03
    ).float()

    base_weights = 1.0 + 2.0 * stationary

    base_loss = (
        base_weights * base_error
    ).mean()

    # Also retain supervision of four recorded
    # legacy wheel components for compatibility.
    wheel_loss = F.smooth_l1_loss(
        p_current[:, 16:20] / 0.2,
        y_current[:, 16:20] / 0.2
    )

    total = (
        position_loss
        + 1.5 * orientation_loss
        + 0.5 * quaternion_norm_loss
        + 0.75 * temporal_loss
        + 0.1 * gripper_loss
        + 0.5 * base_loss
        + 0.1 * wheel_loss
    )

    return total


# ============================================
# INITIALIZE FROM WORKING V1 MODEL
# ============================================

model = CNNLSTM().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

baseline = CNNLSTM().to(DEVICE)

baseline.load_state_dict(
    checkpoint["model_state_dict"]
)

baseline.eval()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)


# ============================================
# VALIDATION
# ============================================

def evaluate_loss(model_to_evaluate, loader):
    model_to_evaluate.eval()
    losses = []

    with torch.no_grad():
        for xp, xc, yp, yc in loader:
            zp = model_to_evaluate(xp)
            zc = model_to_evaluate(xc)

            loss = calculate_loss(
                zp, zc, yp, yc
            )

            losses.append(
                (loss.item(), len(xc))
            )

    return (
        sum(loss * count for loss, count in losses)
        / sum(count for _, count in losses)
    )


# ============================================
# TRAINING
# ============================================

print("===== ECM 2027 CNN + LSTM V2 TRAINING =====")
print("Device:", DEVICE)
print("Training pairs:", len(train_data))
print("Validation pairs:", len(val_data))
print("Test pairs:", len(test_data))
print("Sequence length:", SEQ)

best_val = evaluate_loss(model, val_loader)
initial_val = best_val

best_weights = copy.deepcopy(model.state_dict())
bad_epochs = 0

print("Initial validation loss:", best_val)

for epoch in range(1, EPOCHS + 1):
    model.train()

    train_losses = []

    for xp, xc, yp, yc in train_loader:
        zp = model(xp)
        zc = model(xc)

        loss = calculate_loss(
            zp, zc, yp, yc
        )

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        train_losses.append(
            (loss.item(), len(xc))
        )

    train_loss = (
        sum(value * count for value, count in train_losses)
        / sum(count for _, count in train_losses)
    )

    val_loss = evaluate_loss(
        model, val_loader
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
        f"Best={best_val:.5f}"
    )

    if bad_epochs >= PATIENCE:
        print("Early stopping triggered")
        break

model.load_state_dict(best_weights)
model.eval()


# ============================================
# COMMON TEST METRICS
# ============================================

def orientation_error(pred, target, start):
    qp = pred[:, start:start+4].astype(np.float64)
    qt = target[:, start:start+4].astype(np.float64)

    qp /= np.maximum(
        np.linalg.norm(qp, axis=1, keepdims=True),
        1e-8
    )

    qt /= np.maximum(
        np.linalg.norm(qt, axis=1, keepdims=True),
        1e-8
    )

    dot = np.abs(np.sum(qp * qt, axis=1))

    return np.degrees(
        2.0 * np.arccos(
            np.clip(dot, 0.0, 1.0)
        )
    )


def numpy_native_base(action):
    w1, w2, w3, w4 = (
        action[:, 16:20].T
    )

    return np.stack([
        (w1+w2+w3+w4)/4,
        (-w1+w2+w3-w4)/4,
        (-w1+w2-w3+w4)/4
    ], axis=1)


def collect_predictions(current_model):
    current_model.eval()

    predictions = []
    truths = []

    with torch.no_grad():
        for xp, xc, yp, yc in test_loader:
            z = current_model(xc)

            pred = (
                z * STD + MEAN
            ).cpu().numpy()

            pred[:, 14:16] = np.where(
                z[:, 14:16].cpu().numpy() >= 0,
                1.0, -1.0
            )

            predictions.append(pred)
            truths.append(yc.cpu().numpy())

    return (
        np.concatenate(predictions),
        np.concatenate(truths)
    )


def metrics(pred, target):
    left_pos = np.linalg.norm(
        pred[:, 0:3] - target[:, 0:3],
        axis=1
    )

    right_pos = np.linalg.norm(
        pred[:, 7:10] - target[:, 7:10],
        axis=1
    )

    left_rot = orientation_error(
        pred, target, 3
    )

    right_rot = orientation_error(
        pred, target, 10
    )

    base_pred = numpy_native_base(pred)
    base_true = numpy_native_base(target)

    return {
        "raw_mae": float(
            np.mean(np.abs(pred - target))
        ),
        "left_position_error_m": float(left_pos.mean()),
        "right_position_error_m": float(right_pos.mean()),
        "left_rotation_error_deg": float(left_rot.mean()),
        "right_rotation_error_deg": float(right_rot.mean()),
        "native_base_mae": float(
            np.mean(np.abs(base_pred - base_true))
        ),
        "left_raw_quaternion_min_norm": float(
            np.linalg.norm(
                pred[:, 3:7], axis=1
            ).min()
        ),
        "right_raw_quaternion_min_norm": float(
            np.linalg.norm(
                pred[:, 10:14], axis=1
            ).min()
        ),
        "gripper_accuracy_percent": float(
            100 * np.mean(
                (pred[:, 14:16] >= 0)
                ==
                (target[:, 14:16] >= 0)
            )
        )
    }


v1_predictions, truth = collect_predictions(
    baseline
)

v2_predictions, _ = collect_predictions(
    model
)

v1_metrics = metrics(v1_predictions, truth)
v2_metrics = metrics(v2_predictions, truth)

print("\n===== HELD-OUT TEST COMPARISON =====")

for key in v1_metrics:
    print(
        f"{key:34s} "
        f"V1={v1_metrics[key]:.6f} "
        f"V2={v2_metrics[key]:.6f}"
    )


# ============================================
# STARTUP DIAGNOSTIC
# ============================================

first_frame = torch.from_numpy(
    images[0:1].copy()
)

startup_sequence = first_frame.repeat(
    SEQ, 1, 1, 1
).unsqueeze(0)


def startup_prediction(current_model):
    current_model.eval()

    with torch.no_grad():
        z = current_model(startup_sequence)
        p = z * STD + MEAN

    return p.cpu().numpy()[0]


startup_v1 = startup_prediction(baseline)
startup_v2 = startup_prediction(model)

print("\n===== STARTUP BASE COMMAND =====")

for name, action in [
    ("V1", startup_v1),
    ("V2", startup_v2)
]:
    base = numpy_native_base(
        action[None]
    )[0]

    planar_speed = float(
        np.linalg.norm(base[:2])
    )

    print(
        name,
        "base =", np.round(base, 5),
        "planar speed =", round(planar_speed, 5)
    )


# ============================================
# SAVE NEW CHECKPOINT AND RESULTS
# ============================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": MEAN.cpu().reshape(-1),
    "action_std": STD.cpu().reshape(-1),
    "sequence_length": SEQ,
    "training_objective": "robotics_aware_v2",
    "source_checkpoint": str(BASELINE_PATH),
    "best_validation_loss": best_val,
}, MODEL_PATH)

np.savez_compressed(
    RESULTS_PATH,
    v1_predictions=v1_predictions,
    v2_predictions=v2_predictions,
    ground_truth=truth,
    test_frame_ids=test_ids,
    startup_v1=startup_v1,
    startup_v2=startup_v2
)

report = {
    "initial_validation_loss": initial_val,
    "best_validation_loss": best_val,
    "train_pairs": len(train_data),
    "validation_pairs": len(val_data),
    "test_pairs": len(test_data),
    "v1": v1_metrics,
    "v2": v2_metrics,
}

REPORT_PATH.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n===== SAVED OUTPUTS =====")
print("Model:", MODEL_PATH)
print("Evaluation:", RESULTS_PATH)
print("Report:", REPORT_PATH)

print("\nIMPORTANT:")
print("Original V1 checkpoint remains unchanged.")
print("V2 has not been approved for simulator execution.")
print("No simulator actions executed.")
print("\nSTEP 55 TRAINING COMPLETE")
