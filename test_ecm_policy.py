
import numpy as np
import cv2

from ecm_policy import ECMPolicy

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

policy = ECMPolicy("models/robotics_aware_lstm.pt")

# Upscale images to the official observation dimensions
# for interface testing only.
# This does not recover original image detail.
def make_observation(image):
    rgb = cv2.resize(image, (640, 480))

    return {
        "first_person_camera_rgb": rgb,
        "left_hand_camera_rgb": np.zeros(
            (224, 224, 3), dtype=np.uint8
        ),
        "right_hand_camera_rgb": np.zeros(
            (224, 224, 3), dtype=np.uint8
        ),
        "joint_pos": np.zeros(77, dtype=np.float32),
        "joint_vel": np.zeros(77, dtype=np.float32),
        "eef_pos": np.zeros((2, 3), dtype=np.float32),
        "eef_quat": np.array(
            [[0, 0, 0, 1], [0, 0, 0, 1]],
            dtype=np.float32
        ),
        "gripper_pos": np.zeros(2, dtype=np.float32),
        "actions": np.zeros(19, dtype=np.float32)
    }

print("===== OFFICIAL OBSERVATION ADAPTER TEST =====")

for step in range(20):
    observations = [
        make_observation(data["images"][step]),
        make_observation(data["images"][step + 30])
    ]

    actions = policy.act(observations)

    assert actions.shape == (2, 19)
    assert np.isfinite(actions).all()

    if step == 9:
        policy.reset(0)
        print("Environment 0 reset successfully")

print("Output shape:", actions.shape)
print("Left quaternion norm:",
      np.linalg.norm(actions[0, 3:7]))
print("Right quaternion norm:",
      np.linalg.norm(actions[0, 10:14]))

print("PASS: Observation adapter produces valid 19D arrays")
