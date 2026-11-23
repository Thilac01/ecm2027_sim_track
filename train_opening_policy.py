
from pathlib import Path
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 30
BATCH_SIZE = 16
DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

images = data["images"].astype(np.float32) / 255.0
actions = data["actions"].astype(np.float32)

assert images.shape[0] == actions.shape[0]
assert actions.shape[1] == 20

# Images: N,H,W,C -> N,C,H,W
images = np.transpose(images, (0, 3, 1, 2))

n = len(images)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Chronological split, not a random frame split
x_train = images[:train_end]
x_val = images[train_end:val_end]
x_test = images[val_end:]

y_train = actions[:train_end]
y_val = actions[train_end:val_end]
y_test = actions[val_end:]

# Normalize using training portion only
mean = y_train.mean(axis=0)
std = y_train.std(axis=0)
std = np.maximum(std, 1e-4)

def dataset(x, y):
    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy((y - mean) / std)
    )

train_loader = DataLoader(
    dataset(x_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    dataset(x_val, y_val),
    batch_size=BATCH_SIZE
)

class OpeningPolicy(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),

            nn.Linear(128, 20)
        )

    def forward(self, x):
        return self.network(x)

model = OpeningPolicy().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

loss_fn = nn.MSELoss()

best_val = float("inf")
best_weights = None

print("Training on:", DEVICE)
print("Train:", len(x_train))
print("Validation:", len(x_val))
print("Test:", len(x_test))

for epoch in range(EPOCHS):
    model.train()
    train_losses = []

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        prediction = model(x)
        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    val_losses = []

    with torch.no_grad():
        for x, y in val_loader:
            prediction = model(x)
            val_losses.append(
                loss_fn(prediction, y).item()
            )

    train_loss = float(np.mean(train_losses))
    val_loss = float(np.mean(val_losses))

    if val_loss < best_val:
        best_val = val_loss
        best_weights = copy.deepcopy(model.state_dict())

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"Train={train_loss:.6f} "
        f"Val={val_loss:.6f}"
    )

model.load_state_dict(best_weights)
model.eval()

with torch.no_grad():
    predicted_normalized = model(
        torch.from_numpy(x_test).to(DEVICE)
    ).cpu().numpy()

predicted = predicted_normalized * std + mean

# Baseline: always predict training-set mean
baseline = np.broadcast_to(mean, y_test.shape)

model_mae = np.mean(np.abs(predicted - y_test))
baseline_mae = np.mean(np.abs(baseline - y_test))

print("\n===== TEST RESULTS =====")
print("Model MAE:", model_mae)
print("Mean-action baseline MAE:", baseline_mae)
print(
    "Model improves over baseline:",
    model_mae < baseline_mae
)

# Diagnostic only: these are raw action errors,
# not physical success or quaternion-aware errors.

output = Path("models")
output.mkdir(exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": torch.from_numpy(mean.copy()),
    "action_std": torch.from_numpy(std.copy()),
    "image_shape": (3, 120, 160),
    "action_dim": 20
}, output / "opening_policy.pt")

print("\nSaved models/opening_policy.pt")
