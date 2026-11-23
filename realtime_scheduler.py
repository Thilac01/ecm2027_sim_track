
import numpy as np

from ecm_policy import ECMPolicy

class RealtimeScheduler:
    def __init__(
        self,
        model_path,
        control_hz=50,
        inference_hz=5
    ):
        ratio = control_hz / inference_hz

        if ratio != int(ratio):
            raise ValueError(
                "Control frequency must be divisible "
                "by inference frequency"
            )

        self.interval = int(ratio)

        self.policy = ECMPolicy(model_path)

        self.step_counters = []
        self.last_actions = []
        self.inference_counts = []

    def ensure_environments(self, count):
        self.policy.ensure_environments(count)

        while len(self.step_counters) < count:
            self.step_counters.append(0)
            self.last_actions.append(None)
            self.inference_counts.append(0)

        self.step_counters = self.step_counters[:count]
        self.last_actions = self.last_actions[:count]
        self.inference_counts = self.inference_counts[:count]

    def reset(self, env_index):
        if not 0 <= env_index < len(self.step_counters):
            raise IndexError("Invalid environment index")

        self.policy.reset(env_index)

        self.step_counters[env_index] = 0
        self.last_actions[env_index] = None

    def act(self, observations):
        count = len(observations)

        if count == 0:
            raise ValueError(
                "Observation batch cannot be empty"
            )

        self.ensure_environments(count)

        results = []

        for env_id, observation in enumerate(observations):
            counter = self.step_counters[env_id]

            should_predict = (
                self.last_actions[env_id] is None
                or counter % self.interval == 0
            )

            if should_predict:
                rgb = observation[
                    "first_person_camera_rgb"
                ]

                action = self.policy.policies[
                    env_id
                ].predict(rgb)

                if action.shape != (19,):
                    raise ValueError(
                        "Invalid action dimension"
                    )

                if not np.isfinite(action).all():
                    raise ValueError(
                        "Non-finite action"
                    )

                self.last_actions[env_id] = action.copy()

                self.inference_counts[env_id] += 1

            results.append(
                self.last_actions[env_id].copy()
            )

            self.step_counters[env_id] += 1

        return np.stack(results).astype(
            np.float32
        )

if __name__ == "__main__":
    scheduler = RealtimeScheduler(
        "models/robotics_aware_lstm.pt",
        control_hz=50,
        inference_hz=5
    )

    print("RealtimeScheduler loaded successfully")
    print("Control steps per inference:", scheduler.interval)