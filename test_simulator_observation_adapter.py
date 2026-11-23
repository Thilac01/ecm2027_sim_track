
import cv2
import numpy as np
import torch

from my_chamber_policy import MyPolicy
from simulator_observation_adapter import (
    SimulatorObservationAdapter,
)

torch.set_num_threads(4)

MODEL = "models/robotics_aware_lstm.pt"
DATA = "training_data/open_chamber/opening_dataset.npz"

images = np.load(DATA)["images"]

adapter = SimulatorObservationAdapter()

policy = MyPolicy({
    "checkpoint": MODEL,
    "instruction": "Service the chamber"
})

print("===== ECM 2027 SIMULATOR ADAPTER TEST =====")

def create_simulator_observation(step):
    first_person = []

    for env_id in range(2):
        frame_id = min(
            step // 10 + env_id * 30,
            len(images) - 1
        )

        rgb = cv2.resize(
            images[frame_id],
            (640, 480)
        )

        first_person.append(rgb)

    camera_batch = torch.from_numpy(
        np.stack(first_person).copy()
    )

    return {
        "policy": {
            "first_person_camera_rgb": camera_batch,

            "left_hand_camera_rgb":
                torch.zeros(
                    (2, 224, 224, 3),
                    dtype=torch.uint8
                ),

            "right_hand_camera_rgb":
                torch.zeros(
                    (2, 224, 224, 3),
                    dtype=torch.uint8
                ),

            "actions": torch.zeros((2, 19)),
            "joint_pos": torch.zeros((2, 77)),
            "joint_vel": torch.zeros((2, 77)),

            "eef_pos": torch.zeros((2, 2, 3)),
            "eef_quat": torch.zeros((2, 2, 4)),
            "gripper_pos": torch.zeros((2, 2))
        },

        "embodiment_general_obs": {}
    }

# Validate conversion directly.
sample = create_simulator_observation(0)
converted = adapter.convert(sample)

assert len(converted) == 2

for obs in converted:
    rgb = obs["first_person_camera_rgb"]

    assert rgb.shape == (480, 640, 3)
    assert rgb.dtype == np.uint8

print("Nested observation conversion: PASS")
print("Torch tensor conversion: PASS")
print("Camera shape verification: PASS")

# Test invalid camera shape rejection.
bad = create_simulator_observation(0)

bad["policy"]["first_person_camera_rgb"] = (
    torch.zeros(
        (2, 224, 224, 3),
        dtype=torch.uint8
    )
)

try:
    adapter.convert(bad)
except ValueError:
    print("Invalid camera shape rejection: PASS")
else:
    raise AssertionError(
        "Invalid camera shape was accepted"
    )

# Test the actual CNN + LSTM interface.
for step in range(100):
    simulator_observation = (
        create_simulator_observation(step)
    )

    policy.set_simulator_observations(
        simulator_observation
    )

    actions = policy.get_action()

    assert actions.shape == (2, 19)
    assert np.isfinite(actions).all()

    for start in (3, 10):
        norms = np.linalg.norm(
            actions[:, start:start + 4],
            axis=1
        )

        assert np.allclose(
            norms,
            1.0,
            atol=1e-5
        )

    if step == 49:
        policy.reset_environment(0)
        print("Environment 0 reset")

assert policy.scheduler.inference_counts == [10, 10]
assert policy.accepted_actions == 200
assert policy.rejected_actions == 0

print("\n===== RESULTS =====")
print("Action shape:", actions.shape)
print("Inference counts:",
      policy.scheduler.inference_counts)
print("Accepted actions:", policy.accepted_actions)
print("Rejected actions:", policy.rejected_actions)

print("\nPASS: Nested simulator observations")
print("PASS: PyTorch to NumPy conversion")
print("PASS: Official RGB camera dimensions")
print("PASS: CNN + LSTM inference")
print("PASS: 19D action generation")
print("PASS: ActionGuard validation")
print("PASS: Per-environment reset")

print("\nSTEP 44 OFFLINE TEST COMPLETE")
print("No simulator was started.")