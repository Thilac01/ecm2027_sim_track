
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Load evaluation results
cnn = np.load("evaluation/evaluation_results.npz")
lstm = np.load("evaluation/lstm_results.npz")

# Original recorded data: authoritative ground truth
original = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

original_frames = original["frame_ids"]
original_actions = original["actions"]

cnn_frames = cnn["frame_ids"]
lstm_frames = lstm["frame_ids"]

# Match predictions on identical frame indices
common, cnn_idx, lstm_idx = np.intersect1d(
    cnn_frames,
    lstm_frames,
    return_indices=True
)

if len(common) == 0:
    raise ValueError("No matching evaluation frames")

# Retrieve original actions for matched frames
frame_to_index = {
    int(frame): i
    for i, frame in enumerate(original_frames)
}

if any(int(f) not in frame_to_index for f in common):
    raise ValueError("Evaluation frames missing from dataset")

original_idx = [
    frame_to_index[int(f)] for f in common
]

truth = original_actions[original_idx]

cnn_pred = cnn["predictions"][cnn_idx]
lstm_pred = lstm["predictions"][lstm_idx]

# Diagnose ground-truth differences
cnn_saved_truth = cnn["ground_truth"][cnn_idx]
lstm_saved_truth = lstm["ground_truth"][lstm_idx]

cnn_truth_error = np.max(
    np.abs(cnn_saved_truth - truth)
)
lstm_truth_error = np.max(
    np.abs(lstm_saved_truth - truth)
)

print("===== GROUND TRUTH VALIDATION =====")
print("CNN saved target max difference:", cnn_truth_error)
print("LSTM saved target max difference:", lstm_truth_error)

if max(cnn_truth_error, lstm_truth_error) > 1e-4:
    raise ValueError(
        "Significant target mismatch. "
        "Check preprocessing and frame alignment."
    )

# Use common original targets for fair comparison
cnn_mae = np.mean(np.abs(cnn_pred - truth))
lstm_mae = np.mean(np.abs(lstm_pred - truth))

# Baseline based on training-set mean
train_end = int(len(original_actions) * 0.70)
train_mean = original_actions[:train_end].mean(axis=0)

baseline = np.broadcast_to(train_mean, truth.shape)
baseline_mae = np.mean(np.abs(baseline - truth))

print("\n===== FAIR MODEL COMPARISON =====")
print("Common frames:", len(common))
print(f"Baseline MAE: {baseline_mae:.6f}")
print(f"CNN MAE: {cnn_mae:.6f}")
print(f"CNN + LSTM MAE: {lstm_mae:.6f}")

if lstm_mae < cnn_mae:
    print("Result: LSTM has lower overall MAE")
else:
    print("Result: CNN has lower or equal overall MAE")

# Compare individual channels
print("\n===== PER-CHANNEL MAE =====")
print("Channel | CNN | LSTM")

for ch in range(truth.shape[1]):
    err_cnn = np.mean(np.abs(cnn_pred[:, ch] - truth[:, ch]))
    err_lstm = np.mean(np.abs(lstm_pred[:, ch] - truth[:, ch]))

    print(f"{ch:7d} | {err_cnn:.5f} | {err_lstm:.5f}")

# Visualize selected position channels
channels = [0, 2, 7, 9]

fig, axes = plt.subplots(
    len(channels), 1,
    figsize=(12, 12),
    sharex=True
)

for ax, ch in zip(axes, channels):
    ax.plot(
        common, truth[:, ch],
        label="Recorded", linewidth=2
    )
    ax.plot(
        common, cnn_pred[:, ch],
        label="CNN", linestyle="--"
    )
    ax.plot(
        common, lstm_pred[:, ch],
        label="CNN + LSTM", linestyle=":"
    )

    ax.set_ylabel(f"Action {ch}")
    ax.grid(alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("Frame index")

plt.suptitle("ECM 2027 — CNN vs CNN + LSTM")
plt.tight_layout()

Path("evaluation").mkdir(exist_ok=True)
plt.savefig(
    "evaluation/cnn_vs_lstm.png",
    dpi=180
)
plt.show()

print("\nSaved evaluation/cnn_vs_lstm.png")
