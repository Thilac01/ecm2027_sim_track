
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

DATA_PATH = Path(
    "training_data/open_chamber/opening_dataset.npz"
)
MODEL_PATH = Path("models/opening_policy.pt")

# Same architecture used during training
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

# Load checkpoint safely
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = OpeningPolicy()
model.load_state_dict(
    checkpoint["model_state_dict"]
)
model.eval()

mean = checkpoint["action_mean"].numpy()
std = checkpoint["action_std"].numpy()

# Load prepared images and demonstration actions
data = np.load(DATA_PATH)

images = data["images"].astype(np.float32) / 255.0
actions = data["actions"].astype(np.float32)
frame_ids = data["frame_ids"]

assert images.shape[0] == actions.shape[0]
assert actions.shape[1] == 20

# Same chronological split as training
n = len(images)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

x_test = images[val_end:]
y_test = actions[val_end:]
test_frames = frame_ids[val_end:]

x_test = np.transpose(
    x_test, (0, 3, 1, 2)
)

# Predict actions
with torch.no_grad():
    inputs = torch.from_numpy(x_test)
    predicted_normalized = model(inputs).numpy()

predicted = predicted_normalized * std + mean

# Simple baseline: constant training-set mean
baseline = np.broadcast_to(mean, y_test.shape)

model_mae = np.mean(np.abs(predicted - y_test))
baseline_mae = np.mean(np.abs(baseline - y_test))

per_channel_mae = np.mean(
    np.abs(predicted - y_test), axis=0
)

print("\n===== ECM 2027 CNN EVALUATION =====")
print("Test samples:", len(y_test))
print("Model MAE:", round(float(model_mae), 6))
print("Baseline MAE:", round(float(baseline_mae), 6))

improvement = (
    (baseline_mae - model_mae)
    / max(baseline_mae, 1e-8)
    * 100
)

print("MAE improvement (%):", round(float(improvement), 2))

print("\n===== PER-ACTION ERROR =====")

for i, err in enumerate(per_channel_mae):
    print(f"Action {i:02d}: MAE = {err:.6f}")

# Plot predicted vs recorded actions
output = Path("evaluation")
output.mkdir(exist_ok=True)

fig, axes = plt.subplots(
    4, 1, figsize=(12, 12), sharex=True
)

selected = [0, 2, 7, 9]

for ax, index in zip(axes, selected):
    ax.plot(
        test_frames,
        y_test[:, index],
        label="Recorded",
        linewidth=2
    )
    ax.plot(
        test_frames,
        predicted[:, index],
        label="CNN prediction",
        linestyle="--"
    )
    ax.set_ylabel(f"Action {index}")
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Recorded frame index")

plt.suptitle(
    "ECM 2027 — Predicted vs Recorded Robot Actions"
)
plt.tight_layout()
plt.savefig(
    output / "action_predictions.png",
    dpi=180
)
plt.show()

# Store results for further analysis
np.savez_compressed(
    output / "evaluation_results.npz",
    predictions=predicted,
    ground_truth=y_test,
    baseline=baseline,
    frame_ids=test_frames
)

print("\nSaved evaluation/action_predictions.png")
print("Saved evaluation/evaluation_results.npz")
