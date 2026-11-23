
import cv2
import numpy as np

from ecm_grpc_client import ECMRobotClient

DATA_PATH = (
    "training_data/open_chamber/"
    "opening_dataset.npz"
)

images = np.load(DATA_PATH)["images"]

client = ECMRobotClient()

print("===== GUARDED ECM CLIENT TEST =====")

for step in range(100):
    observations = []

    for env_id in range(2):
        index = min(
            step // 10 + env_id * 30,
            len(images) - 1
        )

        rgb = cv2.resize(
            images[index],
            (640, 480)
        )

        observations.append({
            "first_person_camera_rgb": rgb
        })

    actions = client.act(observations)

    assert actions.shape == (2, 19)
    assert np.isfinite(actions).all()

    if step == 49:
        client.reset(0)
        print("Environment 0 reset")

print("\n===== RESULTS =====")
print("Action shape:", actions.shape)

print(
    "Inference counts:",
    client.scheduler.inference_counts
)

print("Accepted actions:", client.accepted_actions)
print("Rejected actions:", client.rejected_actions)

assert client.accepted_actions == 200
assert client.rejected_actions == 0
assert client.scheduler.inference_counts == [10, 10]

# Test that the numerical guard actually rejects
# a deliberately invalid command.
invalid = actions[0].copy()
invalid[0] = 100.0

try:
    client.guard.validate(invalid, env_id=0)

except ValueError:
    print("Invalid-command rejection: PASS")

else:
    raise AssertionError(
        "Guard failed to reject invalid command"
    )

print("\nPASS: CNN + LSTM inference")
print("PASS: 50 Hz / 5 Hz scheduler")
print("PASS: Numerical command validation")
print("PASS: Two environment operation")
print("PASS: Invalid-command rejection")

print("\nSTEP 41 COMPLETE")
