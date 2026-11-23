
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

EPOCHS = 30
LR = 2e-4
BATCH = 8
SEQ = 4

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

images = data["images"].astype(np.float32) / 255
images = images.transpose(0, 3, 1, 2).copy()
actions = data["actions"].astype(np.float32)
frames = data["frame_ids"]

n = len(actions)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

checkpoint = torch.load(
    "models/opening_lstm_policy.pt",
    map_location="cpu",
    weights_only=True
)

mean = checkpoint["action_mean"].float()
std = checkpoint["action_std"].float()

assert int(checkpoint["sequence_length"]) == SEQ
assert actions.shape[1] == 20

class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten()
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.head = nn.Linear(64, 20)

    def forward(self, x):
        b, t, c, h, w = x.shape

        features = self.cnn(
            x.reshape(b * t, c, h, w)
        )

        features = features.reshape(b, t, -1)
        output, _ = self.lstm(features)

        return self.head(output[:, -1])

model = CNNLSTM()
model.load_state_dict(checkpoint["model_state_dict"])

def make_sequences(start, end):
    xs, ys, ids = [], [], []

    for i in range(max(start, SEQ - 1), end):
        xs.append(images[i-SEQ+1:i+1])
        ys.append(actions[i])
        ids.append(frames[i])

    return (
        torch.tensor(np.array(xs)),
        torch.tensor(np.array(ys)),
        np.asarray(ids)
    )

x_train, y_train, _ = make_sequences(SEQ-1, train_end)
x_val, y_val, _ = make_sequences(train_end, val_end)
x_test, y_test, test_ids = make_sequences(val_end, n)

loader = DataLoader(
    TensorDataset(x_train, y_train),
    batch_size=BATCH,
    shuffle=True
)

def quaternion_loss(pred, target):
    pred = F.normalize(pred, dim=-1, eps=1e-8)
    target = F.normalize(target, dim=-1, eps=1e-8)

    dot = (pred * target).sum(dim=-1)

    # q and -q represent identical rotations
    return (1.0 - dot.square()).mean()

def robotics_loss(z, target):
    # Convert standardized model outputs
    # back to original action coordinates
    pred = z * std + mean

    left_pos = F.smooth_l1_loss(
        pred[:, 0:3] / 0.1,
        target[:, 0:3] / 0.1
    )

    right_pos = F.smooth_l1_loss(
        pred[:, 7:10] / 0.1,
        target[:, 7:10] / 0.1
    )

    left_rot = quaternion_loss(
        pred[:, 3:7],
        target[:, 3:7]
    )

    right_rot = quaternion_loss(
        pred[:, 10:14],
        target[:, 10:14]
    )

    # Logits for binary open/close commands
    grip_target = (target[:, 14:16] >= 0).float()

    grip_loss = F.binary_cross_entropy_with_logits(
        z[:, 14:16],
        grip_target
    )

    base_loss = F.smooth_l1_loss(
        pred[:, 16:20] / 0.2,
        target[:, 16:20] / 0.2
    )

    total = (
        left_pos + right_pos
        + left_rot + right_rot
        + 0.1 * grip_loss
        + 0.25 * base_loss
    )

    return total

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

# Preserve the pretrained checkpoint if
# fine-tuning cannot improve validation loss
model.eval()
with torch.no_grad():
    best_val = robotics_loss(
        model(x_val), y_val
    ).item()

best_weights = copy.deepcopy(model.state_dict())

print("===== ROBOTICS-AWARE FINE-TUNING =====")
print("Train samples:", len(x_train))
print("Validation samples:", len(x_val))
print("Test samples:", len(x_test))
print("Initial validation loss:", best_val)

for epoch in range(EPOCHS):
    model.train()
    losses = []

    for x, y in loader:
        prediction = model(x)
        loss = robotics_loss(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_loss = robotics_loss(
            model(x_val), y_val
        ).item()

    if val_loss < best_val:
        best_val = val_loss
        best_weights = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1:02d} "
        f"Train={np.mean(losses):.5f} "
        f"Val={val_loss:.5f}"
    )

model.load_state_dict(best_weights)
model.eval()

with torch.no_grad():
    z = model(x_test)
    predicted = (z * std + mean).numpy()

# Convert gripper logits into open/close commands
predicted[:, 14:16] = np.where(
    z[:, 14:16].numpy() >= 0,
    1.0, -1.0
)

truth = y_test.numpy()

def position_error(p, y, start):
    return np.linalg.norm(
        p[:, start:start+3] - y[:, start:start+3],
        axis=1
    ).mean()

def rotation_error(p, y, start):
    qp = p[:, start:start+4].astype(np.float64)
    qy = y[:, start:start+4].astype(np.float64)

    qp /= np.maximum(
        np.linalg.norm(qp, axis=1, keepdims=True), 1e-8
    )
    qy /= np.maximum(
        np.linalg.norm(qy, axis=1, keepdims=True), 1e-8
    )

    dots = np.abs(np.sum(qp * qy, axis=1))
    return np.degrees(
        2 * np.arccos(np.clip(dots, 0, 1))
    ).mean()

print("\n===== TEST RESULTS =====")
print("Raw MAE:", np.mean(np.abs(predicted - truth)))

print("Left position error (m):",
      position_error(predicted, truth, 0))
print("Right position error (m):",
      position_error(predicted, truth, 7))

print("Left rotation error (deg):",
      rotation_error(predicted, truth, 3))
print("Right rotation error (deg):",
      rotation_error(predicted, truth, 10))

print("Base MAE:",
      np.mean(np.abs(
          predicted[:, 16:20] - truth[:, 16:20]
      )))

print("Gripper accuracy:",
      np.mean(
          (predicted[:, 14:16] >= 0)
          == (truth[:, 14:16] >= 0)
      ) * 100)

Path("models").mkdir(exist_ok=True)
Path("evaluation").mkdir(exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": mean,
    "action_std": std,
    "sequence_length": SEQ,
    "training_objective": "robotics_aware_v1"
}, "models/robotics_aware_lstm.pt")

np.savez_compressed(
    "evaluation/robotics_aware_lstm_results.npz",
    predictions=predicted,
    ground_truth=truth,
    frame_ids=test_ids
)

print("\nModel and evaluation results saved.")
