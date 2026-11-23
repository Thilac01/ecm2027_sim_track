
from pathlib import Path
import numpy as np

from offline_policy_adapter import RobotPolicy

MODEL = "models/robotics_aware_lstm.pt"
DATASET = (
    "training_data/open_chamber/opening_dataset.npz"
)

data = np.load(DATASET)
images = data["images"]
frame_ids = data["frame_ids"]

# Independent policy memory per environment
policies = [
    RobotPolicy(MODEL),
    RobotPolicy(MODEL)
]

# Different recording positions simulate
# two independently progressing environments.
offsets = [0, 30]

outputs = [[], []]

print("===== ECM 2027 BATCHED POLICY TEST =====")

for step in range(30):

    for env_id, policy in enumerate(policies):
        image_id = step + offsets[env_id]

        image = images[image_id]
        action = policy.predict(image)

        assert action.shape == (19,)
        assert np.isfinite(action).all()

        for start in [3, 10]:
            q = action[start:start + 4]
            assert np.isclose(
                np.linalg.norm(q),
                1.0,
                atol=1e-5
            )

        outputs[env_id].append(action.copy())

    # Simulate an episode reset in env 0 only
    if step == 14:
        policies[0].reset()
        print("Environment 0 reset at step 14")

        # Environment 1 must retain its history
        assert len(policies[1].history) == policies[1].seq_len

print("\n===== RESULTS =====")

for env_id, commands in enumerate(outputs):
    commands = np.asarray(commands)

    print(f"\nEnvironment {env_id}")
    print("Output shape:", commands.shape)
    print("Finite commands:",
          np.isfinite(commands).all())
    print("First base command:",
          commands[0, 16:19])

    Path("evaluation").mkdir(exist_ok=True)

    np.save(
        f"evaluation/mock_env_{env_id}_actions.npy",
        commands
    )

print("\nPASS: Batched policy memory and outputs validated.")
