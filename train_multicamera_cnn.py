
from pathlib import Path
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 40
BATCH_SIZE = 8
LR = 1e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))

DEVICE = torch.device("cpu")

DATA_PATH = Path(
    "training_data/multicamera_opening/"
    "multicamera_dataset.npz"
)

data = np.load(DATA_PATH)

def prepare_images(name):
    images = data[name].astype(np.float32) / 255.0
    return np.transpose(images, (0, 3, 1, 2))

front = prepare_images("first_person")
left = prepare_images("left_hand")
right = prepare_images("right_hand")

actions = data["actions"].astype(np.float32)
frame_ids = data["frame_ids"]

n = len(actions)

assert len(front) == len(left) == len(right) == n
assert actions.shape[1] == 20

train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Normalize actions using training samples only
mean = actions[:train_end].mean(axis=0)
std = np.maximum(
    actions[:train_end].std(axis=0),
    1e-4
)

targets = (actions - mean) / std

def make_dataset(start, end):
    return TensorDataset(
        torch.from_numpy(front[start:end]),
        torch.from_numpy(left[start:end]),
        torch.from_numpy(right[start:end]),
        torch.from_numpy(targets[start:end])
    )

train_loader = DataLoader(
    make_dataset(0, train_end),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    make_dataset(train_end, val_end),
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    make_dataset(val_end, n),
    batch_size=BATCH_SIZE
)

# Shared encoder for all three cameras
class CameraEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),

            nn.Linear(64 * 2 * 2, 64),
            nn.ReLU()
        )

    def forward(self, x):
        return self.network(x)


class MultiCameraCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = CameraEncoder()

        # Three cameras: 64 features each
        self.head = nn.Sequential(
            nn.Linear(64 * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 20)
        )

    def forward(self, front, left, right):
        f1 = self.encoder(front)
        f2 = self.encoder(left)
        f3 = self.encoder(right)

        fused = torch.cat([f1, f2, f3], dim=1)

        return self.head(fused)


model = MultiCameraCNN().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

loss_fn = nn.MSELoss()

best_val = float("inf")
best_weights = None

print("===== MULTICAMERA CNN =====")
print("Device:", DEVICE)
print("Train:", train_end)
print("Validation:", val_end - train_end)
print("Test:", n - val_end)

for epoch in range(EPOCHS):

    model.train()
    train_losses = []

    for f, l, r, y in train_loader:
        prediction = model(f, l, r)
        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()

    val_losses = []

    with torch.no_grad():
        for f, l, r, y in val_loader:
            prediction = model(f, l, r)
            val_losses.append(
                loss_fn(prediction, y).item()
            )

    train_loss = float(np.mean(train_losses))
    val_loss = float(np.mean(val_losses))

    if val_loss < best_val:
        best_val = val_loss
        best_weights = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} "
        f"Train={train_loss:.6f} "
        f"Val={val_loss:.6f}"
    )

model.load_state_dict(best_weights)
model.eval()

predictions = []

with torch.no_grad():
    for f, l, r, y in test_loader:
        output = model(f, l, r)
        predictions.append(output.numpy())

predictions = np.concatenate(predictions)

# Denormalize into original action units
predictions = predictions * std + mean
ground_truth = actions[val_end:]

baseline = np.broadcast_to(
    mean, ground_truth.shape
)

model_mae = np.mean(
    np.abs(predictions - ground_truth)
)

baseline_mae = np.mean(
    np.abs(baseline - ground_truth)
)

print("\n===== FINAL RESULTS =====")
print(f"Multi-camera CNN MAE: {model_mae:.6f}")
print(f"Baseline MAE: {baseline_mae:.6f}")

print("\n===== PER-GROUP MAE =====")

groups = {
    "Left arm": list(range(0, 7)),
    "Right arm": list(range(7, 14)),
    "Grippers": [14, 15],
    "Base": list(range(16, 20))
}

for name, indices in groups.items():
    error = np.mean(
        np.abs(
            predictions[:, indices]
            - ground_truth[:, indices]
        )
    )
    print(f"{name}: {error:.6f}")

Path("models").mkdir(exist_ok=True)
Path("evaluation").mkdir(exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": torch.from_numpy(mean.copy()),
    "action_std": torch.from_numpy(std.copy()),
    "camera_order": [
        "first_person",
        "left_hand",
        "right_hand"
    ],
    "action_dim": 20
}, "models/multicamera_cnn.pt")

np.savez_compressed(
    "evaluation/multicamera_cnn_results.npz",
    predictions=predictions,
    ground_truth=ground_truth,
    frame_ids=frame_ids[val_end:]
)

print("\nSaved:")
print("models/multicamera_cnn.pt")
print("evaluation/multicamera_cnn_results.npz")
