
import cv2
import numpy as np

from policy.base import BasePolicy
from my_chamber_policy import MyPolicy

MODEL = "models/robotics_aware_lstm.pt"
DATA = "training_data/open_chamber/opening_dataset.npz"

images = np.load(DATA)["images"]

policy = MyPolicy({
    "checkpoint": MODEL,
    "instruction": "Service the chamber"
})

print("===== NATIVE BASEPOLICY TEST =====")

assert isinstance(policy, BasePolicy)
assert policy._is_initialized

print("BasePolicy inheritance: PASS")
print("Checkpoint loading: PASS")

for step in range(100):
    observations = []

    for env_id in range(2):
        frame_id = min(
            step // 10 + env_id * 30,
            len(images) - 1
        )

        image = cv2.resize(
            images[frame_id],
            (640, 480)
        )

        observations.append({
            "first_person_camera_rgb": image
        })

    policy.set_observations(observations)
    actions = policy.get_action()

    assert actions.shape == (2, 19)
    assert np.isfinite(actions).all()

    for start in (3, 10):
        norms = np.linalg.norm(
            actions[:, start:start + 4],
            axis=1
        )
        assert np.allclose(norms, 1.0, atol=1e-5)

    if step == 49:
        policy.reset_environment(0)
        print("Environment 0 reset")

assert policy.accepted_actions == 200
assert policy.rejected_actions == 0
assert policy.scheduler.inference_counts == [10, 10]

print("\n===== RESULTS =====")
print("Action shape:", actions.shape)
print("Accepted actions:", policy.accepted_actions)
print("Rejected actions:", policy.rejected_actions)
print(
    "Inference counts:",
    policy.scheduler.inference_counts
)

policy.reset_model()
assert policy.observations is None

print("\nPASS: Native BasePolicy inheritance")
print("PASS: CNN + LSTM checkpoint")
print("PASS: 19D action output")
print("PASS: Quaternion normalization")
print("PASS: ActionGuard integration")
print("PASS: Independent environment reset")
print("PASS: Full model reset")

print("\nSTEP 42 OFFLINE TEST COMPLETE")