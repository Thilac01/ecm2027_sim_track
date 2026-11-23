
import numpy as np
import matplotlib.pyplot as plt

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

images = data["images"]
actions = data["actions"]
frames = data["frame_ids"]

print("Image shape:", images.shape)
print("Action shape:", actions.shape)
print("Total pairs:", len(images))
print("All actions finite:", np.isfinite(actions).all())

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

sample_ids = np.linspace(
    0, len(images) - 1, 10, dtype=int
)

for ax, idx in zip(axes.flat, sample_ids):
    ax.imshow(images[idx])
    ax.set_title(
        f"Frame {frames[idx]}\n"
        f"Action x: {actions[idx, 0]:.3f}"
    )
    ax.axis("off")

plt.tight_layout()
plt.savefig("opening_training_samples.png", dpi=160)
plt.show()
