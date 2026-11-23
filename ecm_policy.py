
import numpy as np

from offline_policy_adapter import RobotPolicy


class ECMPolicy:
    def __init__(self, model_path):
        self.model_path = model_path
        self.policies = []

    def ensure_environments(self, count):
        while len(self.policies) < count:
            self.policies.append(
                RobotPolicy(self.model_path)
            )

        if len(self.policies) > count:
            self.policies = self.policies[:count]

    def reset(self, env_index):
        if not 0 <= env_index < len(self.policies):
            raise IndexError("Invalid environment index")

        self.policies[env_index].reset()

    def act(self, observations):
        self.ensure_environments(
            len(observations)
        )

        results = []

        for i, observation in enumerate(observations):
            image = observation[
                "first_person_camera_rgb"
            ]

            if image.shape != (480, 640, 3):
                raise ValueError(
                    f"Invalid camera shape: {image.shape}"
                )

            if image.dtype != np.uint8:
                raise ValueError(
                    "Camera must be uint8 RGB"
                )

            action = self.policies[i].predict(image)

            if action.shape != (19,):
                raise ValueError(
                    "Action must have 19 dimensions"
                )

            if not np.isfinite(action).all():
                raise ValueError(
                    "Non-finite action detected"
                )

            results.append(action)

        return np.stack(
            results
        ).astype(np.float32)


if __name__ == "__main__":
    policy = ECMPolicy(
        "models/robotics_aware_lstm.pt"
    )

    policy.ensure_environments(2)

    print("ECMPolicy loaded successfully")
    print("Environments:", len(policy.policies))
