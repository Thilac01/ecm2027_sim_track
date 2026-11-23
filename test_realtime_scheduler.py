
import cv2
import numpy as np
import torch

from realtime_scheduler import RealtimeScheduler

torch.set_num_threads(4)

DATA_PATH = (
    "training_data/open_chamber/"
    "opening_dataset.npz"
)

MODEL_PATH = "models/robotics_aware_lstm.pt"

data = np.load(DATA_PATH)

images = data["images"]

scheduler = RealtimeScheduler(
    model_path=MODEL_PATH,
    control_hz=50,
    inference_hz=5
)

def make_observation(image):
    image = cv2.resize(
        image,
        (640, 480),
        interpolation=cv2.INTER_LINEAR
    )

    return {
        "first_person_camera_rgb": image
    }

TOTAL_STEPS = 100
ENV_COUNT = 2

previous_actions = [None] * ENV_COUNT

print("===== ECM 2027 REAL-TIME SCHEDULER TEST =====")

for step in range(TOTAL_STEPS):
    frame0 = min(
        step // 10,
        len(images) - 1
    )

    frame1 = min(
        step // 10 + 30,
        len(images) - 1
    )

    observations = [
        make_observation(images[frame0]),
        make_observation(images[frame1])
    ]

    actions = scheduler.act(observations)

    assert actions.shape == (ENV_COUNT, 19)
    assert np.isfinite(actions).all()

    for env_id in range(ENV_COUNT):
        action = actions[env_id]

        # Validate quaternion norms.
        for start in [3, 10]:
            q = action[start:start + 4]

            assert np.isclose(
                np.linalg.norm(q),
                1.0,
                atol=1e-5
            ), "Invalid quaternion norm"

        # On non-inference steps, output should
        # remain identical to previous command.
        if (
            previous_actions[env_id] is not None
            and scheduler.step_counters[env_id] % 10 != 1
        ):
            assert np.array_equal(
                action,
                previous_actions[env_id]
            ), "Action changed between inference steps"

        previous_actions[env_id] = action.copy()

    if step == 49:
        scheduler.reset(0)

        previous_actions[0] = None

        print(
            "Environment 0 reset after step 49"
        )

print("\n===== TEST RESULTS =====")

print("Total control steps:", TOTAL_STEPS)
print("Environments:", ENV_COUNT)

print("Control frequency: 50 Hz")
print("Inference frequency: 5 Hz")
print("Control steps per inference:", scheduler.interval)

for env_id in range(ENV_COUNT):
    print(f"\nEnvironment {env_id}")
    print(
        "Inference count:",
        scheduler.inference_counts[env_id]
    )
    print(
        "Final step counter:",
        scheduler.step_counters[env_id]
    )

assert scheduler.inference_counts == [10, 10]

print("\n===== FINAL STATUS =====")
print("PASS: 19D action validation")
print("PASS: Quaternion validation")
print("PASS: Independent environment histories")
print("PASS: Environment reset")
print("PASS: 50 Hz / 5 Hz scheduler")

print("\nSTEP 36 COMPLETED SUCCESSFULLY")