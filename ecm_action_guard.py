
import numpy as np


class ActionGuard:
    def __init__(
        self,
        max_position_step=None,
        max_rotation_step_deg=None,
        max_base_velocity=None
    ):
        # Optional engineering limits.
        # None means not yet established.
        self.max_position_step = max_position_step
        self.max_rotation_step_deg = max_rotation_step_deg
        self.max_base_velocity = max_base_velocity
        self.previous = {}

    def reset(self, env_id):
        self.previous.pop(env_id, None)

    @staticmethod
    def rotation_change_deg(q1, q2):
        dot = abs(float(np.dot(q1, q2)))
        dot = np.clip(dot, 0.0, 1.0)
        return float(np.degrees(2 * np.arccos(dot)))

    def validate(self, action, env_id=0):
        a = np.asarray(action, dtype=np.float64).copy()

        if a.shape != (19,):
            raise ValueError("Expected 19D action")

        if not np.isfinite(a).all():
            raise ValueError("Non-finite action")

        # Evaluator numerical protection limits.
        for start in (0, 7):
            if np.any(np.abs(a[start:start+3]) > 10.0):
                raise ValueError("Arm position exceeds numerical limit")

        if np.any(np.abs(a[16:19]) > 10.0):
            raise ValueError("Base command exceeds numerical limit")

        # Quaternion validation and normalization.
        for start in (3, 10):
            q = a[start:start+4]
            norm = np.linalg.norm(q)

            if norm < 1e-6:
                raise ValueError("Invalid quaternion norm")

            a[start:start+4] = q / norm

        # Standardize gripper sign.
        a[14:16] = np.where(a[14:16] < 0, -1.0, 1.0)

        prev = self.previous.get(env_id)

        if prev is not None:
            for start in (0, 7):
                dp = np.linalg.norm(
                    a[start:start+3] - prev[start:start+3]
                )

                if (
                    self.max_position_step is not None
                    and dp > self.max_position_step
                ):
                    raise ValueError(
                        f"Excessive target-position step: {dp:.4f} m"
                    )

            for start in (3, 10):
                angle = self.rotation_change_deg(
                    a[start:start+4],
                    prev[start:start+4]
                )

                if (
                    self.max_rotation_step_deg is not None
                    and angle > self.max_rotation_step_deg
                ):
                    raise ValueError(
                        f"Excessive orientation step: {angle:.2f} deg"
                    )

        if self.max_base_velocity is not None:
            limits = np.asarray(
                self.max_base_velocity, dtype=float
            )

            if np.any(np.abs(a[16:19]) > limits):
                raise ValueError("Configured base velocity limit exceeded")

        self.previous[env_id] = a.copy()

        return a.astype(np.float32)
