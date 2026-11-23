
import numpy as np

from policy.base import BasePolicy
from realtime_scheduler import RealtimeScheduler
from ecm_action_guard import ActionGuard
from simulator_observation_adapter import (
    SimulatorObservationAdapter,
)

class MyPolicy(BasePolicy):
    """
    ECM 2027 Galbot-Mobile CNN + LSTM policy.

    Supports:
        - Nested simulator observation conversion
        - Batched RGB observations
        - 19D action generation
        - 50 Hz / 5 Hz scheduling
        - Numerical command validation
        - Per-environment reset
        - Offline integration testing

    Simulator rollout is intentionally disabled.
    """

    def get_model(self, usr_args):
        self.checkpoint = usr_args.get(
            "checkpoint",
            "models/robotics_aware_lstm.pt"
        )

        self.scheduler = RealtimeScheduler(
            model_path=self.checkpoint,
            control_hz=50,
            inference_hz=5
        )

        self.guard = ActionGuard()
        self.adapter = SimulatorObservationAdapter()

        self.observations = None

        self.accepted_actions = 0
        self.rejected_actions = 0

        self.model = self.scheduler.policy

        return self.model

    def set_observations(self, observations):
        """
        Accept already-decoded observations.
        Used by the Step 42 offline test.
        """
        if not isinstance(observations, (list, tuple)):
            raise TypeError(
                "Expected list of observations"
            )

        if len(observations) == 0:
            raise ValueError("Empty observation batch")

        checked = []

        for obs in observations:
            if not isinstance(obs, dict):
                raise TypeError(
                    "Each observation must be a dictionary"
                )

            if "first_person_camera_rgb" not in obs:
                raise KeyError(
                    "Missing first_person_camera_rgb"
                )

            image = np.asarray(
                obs["first_person_camera_rgb"]
            )

            if image.shape != (480, 640, 3):
                raise ValueError(
                    f"Unexpected RGB shape: {image.shape}"
                )

            if image.dtype != np.uint8:
                raise TypeError(
                    "Expected uint8 RGB image"
                )

            checked.append({
                "first_person_camera_rgb":
                    np.ascontiguousarray(image)
            })

        self.observations = checked

    def set_simulator_observations(self, observation):
        """
        Convert nested batched simulator observations.

        Expected:
            {
                "policy": {...},
                "embodiment_general_obs": {...}
            }
        """
        converted = self.adapter.convert(observation)
        self.set_observations(converted)

    def get_action(self):
        if self.observations is None:
            raise RuntimeError(
                "Set observations before get_action()"
            )

        actions = self.scheduler.act(
            self.observations
        )

        validated = []

        for env_id, action in enumerate(actions):
            try:
                checked = self.guard.validate(
                    action,
                    env_id=env_id
                )

            except ValueError as error:
                self.rejected_actions += 1

                raise RuntimeError(
                    f"Environment {env_id}: "
                    f"invalid command: {error}"
                ) from error

            validated.append(checked)
            self.accepted_actions += 1

        return np.stack(validated).astype(
            np.float32
        )

    def reset_environment(self, env_id):
        self.scheduler.reset(env_id)
        self.guard.reset(env_id)

    def reset_model(self):
        self.scheduler = RealtimeScheduler(
            model_path=self.checkpoint,
            control_hz=50,
            inference_hz=5
        )

        self.guard = ActionGuard()
        self.adapter = SimulatorObservationAdapter()

        self.observations = None
        self.model = self.scheduler.policy

    def eval(
        self,
        task_env,
        observation,
        usr_args,
        video_writer
    ):
        raise RuntimeError(
            "Live simulator evaluation is disabled. "
            "Verify robot-frame initialization, "
            "workspace constraints, and episode "
            "completion handling before stepping."
        )

if __name__ == "__main__":
    policy = MyPolicy({
        "checkpoint": "models/robotics_aware_lstm.pt",
        "instruction": "Service the chamber"
    })

    print("MyPolicy loaded successfully")
    print("Checkpoint:", policy.checkpoint)
    print("Instruction:", policy.instruction)