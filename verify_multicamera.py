
import numpy as np
import matplotlib.pyplot as plt

path = (
    "training_data/multicamera_opening/"
    "multicamera_dataset.npz"
)

data = np.load(path)

cameras = [
    "first_person",
    "left_hand",
    "right_hand"
]

print("===== MULTICAMERA VALIDATION =====")

for camera in cameras:
    print(camera, data[camera].shape)

print("Actions:", data["actions"].shape)
print("Frame indices:", data["frame_ids"].shape)

assert all(
    len(data[camera]) == len(data["actions"])
    for camera in cameras
)

assert np.isfinite(data["actions"]).all()
assert np.array_equal(
    data["frame_ids"],
    np.arange(0, 750, 6)
)

# Compare with original single-camera dataset
original = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

assert np.array_equal(
    original["frame_ids"],
    data["frame_ids"]
)

assert np.array_equal(
    original["actions"],
    data["actions"]
)

print("Original actions match: True")
print("Frame indices match: True")

# Show all three cameras at matching timestamps
sample_indices = [0, 25, 50, 75, 100, 124]

fig, axes = plt.subplots(
    3, len(sample_indices),
    figsize=(16, 8)
)

for row, camera in enumerate(cameras):
    for col, index in enumerate(sample_indices):
        ax = axes[row, col]
        ax.imshow(data[camera][index])
        ax.axis("off")

        if row == 0:
            ax.set_title(
                f"Frame {data['frame_ids'][index]}"
            )

        if col == 0:
            ax.set_ylabel(camera, fontsize=10)

plt.tight_layout()
plt.savefig(
    "multicamera_verification.png",
    dpi=160
)
plt.show()

print("Saved multicamera_verification.png")
