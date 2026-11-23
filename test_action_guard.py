
import numpy as np
from ecm_action_guard import ActionGuard

guard = ActionGuard()

data = np.load("evaluation/offline_policy_stream.npz")
actions = data["actions"]

accepted = 0
rejected = 0

print("===== ECM 2027 ACTION GUARD TEST =====")

for i, action in enumerate(actions):
    try:
        checked = guard.validate(action, env_id=0)

        assert checked.shape == (19,)
        assert np.isfinite(checked).all()

        for start in (3, 10):
            assert np.isclose(
                np.linalg.norm(checked[start:start+4]),
                1.0,
                atol=1e-5
            )

        accepted += 1

    except ValueError as error:
        rejected += 1
        print(f"Command {i} rejected: {error}")

print("\nAccepted:", accepted)
print("Rejected:", rejected)
print("Numerical validation completed.")
print("No simulator commands were sent.")
