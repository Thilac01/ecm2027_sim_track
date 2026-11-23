
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

SEQ_LEN = 4
EPOCHS = 40
BATCH_SIZE = 8

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

images = data["images"].astype(np.float32) / 255.0
actions = data["actions"].astype(np.float32)
frames = data["frame_ids"]

# N,H,W,C -> N,C,H,W
images = images.transpose(0, 3, 1, 2)

n = len(images)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Same normalization as the original CNN
mean = actions[:train_end].mean(axis=0)
std = np.maximum(
    actions[:train_end].std(axis=0), 1e-4
)

normalized_actions = (actions - mean) / std

# Create temporal windows.
# Each window predicts the action at its last frame.
# Windows may use earlier historical context,
# but labels belong only to their own split.
def make_sequences(start, end):
    xs, ys, ids = [], [], []

    for i in range(max(start, SEQ_LEN - 1), end):
        xs.append(images[i - SEQ_LEN + 1:i + 1])
        ys.append(normalized_actions[i])
        ids.append(frames[i])

    return (
        torch.tensor(np.array(xs), dtype=torch.float32),
        torch.tensor(np.array(ys), dtype=torch.float32),
        np.array(ids)
    )

x_train, y_train, _ = make_sequences(
    SEQ_LEN - 1, train_end
)
x_val, y_val, _ = make_sequences(
    train_end, val_end
)
x_test, y_test, test_ids = make_sequences(
    val_end, n
)

train_loader = DataLoader(
    TensorDataset(x_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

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
            input_size=64 * 2 * 2,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.head = nn.Linear(64, 20)

    def forward(self, x):
        batch, seq, c, h, w = x.shape

        x = x.reshape(batch * seq, c, h, w)
        features = self.cnn(x)

        features = features.reshape(batch, seq, -1)

        output, _ = self.lstm(features)

        return self.head(output[:, -1, :])

model = CNNLSTM()
optimizer = torch.optim.Adam(
    model.parameters(), lr=1e-3
)
loss_fn = nn.MSELoss()

best_loss = float("inf")
best_weights = None

print("===== CNN + LSTM TRAINING =====")
print("Training samples:", len(x_train))
print("Validation samples:", len(x_val))
print("Test samples:", len(x_test))

for epoch in range(EPOCHS):
    model.train()
    losses = []

    for x, y in train_loader:
        prediction = model(x)
        loss = loss_fn(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        validation_prediction = model(x_val)
        validation_loss = loss_fn(
            validation_prediction, y_val
        ).item()

    if validation_loss < best_loss:
        best_loss = validation_loss
        best_weights = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1:02d} "
        f"Train={np.mean(losses):.5f} "
        f"Val={validation_loss:.5f}"
    )

model.load_state_dict(best_weights)
model.eval()

with torch.no_grad():
    pred = model(x_test).numpy()

pred = pred * std + mean
actual = y_test.numpy() * std + mean

# Compare with the same constant-action baseline
baseline = np.broadcast_to(mean, actual.shape)

model_mae = np.mean(np.abs(pred - actual))
baseline_mae = np.mean(np.abs(baseline - actual))

print("\n===== CNN + LSTM RESULTS =====")
print("Model MAE:", model_mae)
print("Baseline MAE:", baseline_mae)

Path("models").mkdir(exist_ok=True)
Path("evaluation").mkdir(exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "action_mean": torch.from_numpy(mean.copy()),
    "action_std": torch.from_numpy(std.copy()),
    "sequence_length": SEQ_LEN
}, "models/opening_lstm_policy.pt")

np.savez_compressed(
    "evaluation/lstm_results.npz",
    predictions=pred,
    ground_truth=actual,
    frame_ids=test_ids
)

print("\nSaved:")
print("models/opening_lstm_policy.pt")
print("evaluation/lstm_results.npz")
