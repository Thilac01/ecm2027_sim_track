
import numpy as np
import torch

from robofinals.distributed.chamber_schema import (
    OBSERVATION_SCHEMA,
)


class SimulatorObservationAdapter:
    """
    Converts ECM 2027 batched simulator observations
    into the image dictionaries expected by ECMPolicy.

    No simulator execution or robot control.
    """

    CAMERA_KEY = "first_person_camera_rgb"

    def __init__(self):
        self.schema = {
            name: (dtype, tuple(shape))
            for name, dtype, shape in OBSERVATION_SCHEMA
        }

        self.expected_shapes = {
            "first_person_camera_rgb": (480, 640, 3),
            "left_hand_camera_rgb": (224, 224, 3),
            "right_hand_camera_rgb": (224, 224, 3),
        }

    @staticmethod
    def to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()

        return np.asarray(value)

    def merge_groups(self, observation):
        if not isinstance(observation, dict):
            raise TypeError("Expected observation dictionary")

        # A direct dictionary is also accepted for
        # testing already-decoded observations.
        if self.CAMERA_KEY in observation:
            return observation

        if "policy" not in observation:
            raise KeyError(
                "Missing observation['policy']"
            )

        policy_group = observation["policy"]

        if not isinstance(policy_group, dict):
            raise TypeError(
                "Observation policy group must be a dictionary"
            )

        merged = dict(policy_group)

        general = observation.get(
            "embodiment_general_obs", {}
        )

        if not isinstance(general, dict):
            raise TypeError(
                "embodiment_general_obs must be a dictionary"
            )

        for key, value in general.items():
            if key in merged:
                raise ValueError(
                    f"Duplicate observation key: {key}"
                )
            merged[key] = value

        return merged

    def convert(self, observation):
        merged = self.merge_groups(observation)

        if self.CAMERA_KEY not in merged:
            raise KeyError(
                f"Missing {self.CAMERA_KEY}"
            )

        camera = self.to_numpy(
            merged[self.CAMERA_KEY]
        )

        if camera.ndim != 4:
            raise ValueError(
                "Expected batched RGB image with shape "
                "(N, 480, 640, 3), "
                f"received {camera.shape}"
            )

        if camera.shape[0] == 0:
            raise ValueError("Empty environment batch")

        if camera.shape[1:] != (480, 640, 3):
            raise ValueError(
                f"Unexpected head camera shape: {camera.shape}"
            )

        if camera.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8 RGB image, got {camera.dtype}"
            )

        batch_size = camera.shape[0]

        # Validate every other schema field that is
        # present, without requiring unused fields
        # during synthetic offline tests.
        for name, (dtype, shape) in self.schema.items():
            if name not in merged:
                continue

            value = self.to_numpy(merged[name])

            expected_shape = (batch_size,) + shape

            if value.shape != expected_shape:
                raise ValueError(
                    f"{name}: expected {expected_shape}, "
                    f"received {value.shape}"
                )

            if value.dtype != np.dtype(dtype):
                raise TypeError(
                    f"{name}: expected {dtype}, "
                    f"received {value.dtype}"
                )

            if np.issubdtype(value.dtype, np.floating):
                if not np.isfinite(value).all():
                    raise ValueError(
                        f"{name}: non-finite values"
                    )

        # Keep only camera data needed by the
        # current single-camera CNN + LSTM.
        result = []

        for env_id in range(batch_size):
            result.append({
                "first_person_camera_rgb":
                    np.ascontiguousarray(camera[env_id])
            })

        return result


if __name__ == "__main__":
    adapter = SimulatorObservationAdapter()

    print("SimulatorObservationAdapter loaded")
    print("Camera:", adapter.CAMERA_KEY)
    print(
        "Expected shape:",
        adapter.expected_shapes[adapter.CAMERA_KEY]
    )
