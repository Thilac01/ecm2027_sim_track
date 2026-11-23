import numpy as np

cnn = np.load("evaluation/evaluation_results.npz")
lstm = np.load("evaluation/lstm_results.npz")
original = np.load("training_data/open_chamber/opening_dataset.npz")

original_frames = original["frame_ids"]
original_actions = original["actions"]

cnn_frames = cnn["frame_ids"]
lstm_frames = lstm["frame_ids"]

common, cnn_idx, lstm_idx = np.intersect1d(
    cnn_frames, lstm_frames, return_indices=True
)

frame_to_index = {int(f): i for i, f in enumerate(original_frames)}
truth = original_actions[[frame_to_index[int(f)] for f in common]]

cnn_pred = cnn["predictions"][cnn_idx]
lstm_pred = lstm["predictions"][lstm_idx]

groups = {
    "Left arm (0-6)": list(range(0, 7)),
    "Right arm (7-13)": list(range(7, 14)),
    "Grippers (14-15)": [14, 15],
    "Base (16-19)": list(range(16, 20)),
}

print("===== GROUPED ERROR ANALYSIS =====")

for name, idxs in groups.items():
    cnn_mae = np.mean(np.abs(cnn_pred[:, idxs] - truth[:, idxs]))
    lstm_mae = np.mean(np.abs(lstm_pred[:, idxs] - truth[:, idxs]))

    better = "LSTM" if lstm_mae < cnn_mae else "CNN"

    print(f"\n{name}")
    print(f"  CNN MAE:  {cnn_mae:.6f}")
    print(f"  LSTM MAE: {lstm_mae:.6f}")
    print(f"  Better:   {better}")