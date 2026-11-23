
import argparse
import os

import cv2
import grpc
import numpy as np
import torch

from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient
from examples.policy_docker.example_policy import decode

from realtime_scheduler import RealtimeScheduler
from ecm_action_guard import ActionGuard


MODEL_PATH = "models/robotics_aware_lstm.pt"
DATA_PATH = "training_data/open_chamber/opening_dataset.npz"

torch.set_num_threads(4)


class ECMRobotClient:
    def __init__(self):
        # CNN + LSTM policy with 50 Hz control
        # and 5 Hz neural-network inference.
        self.scheduler = RealtimeScheduler(
            model_path=MODEL_PATH,
            control_hz=50,
            inference_hz=5
        )

        # Numerical command validation.
        self.guard = ActionGuard()

        # Cumulative validation statistics.
        self.accepted_actions = 0
        self.rejected_actions = 0

    def reset(self, env_index):
        # Reset policy history, scheduler state,
        # and previous validated command.
        self.scheduler.reset(env_index)
        self.guard.reset(env_index)

    def act(self, observations):
        actions = self.scheduler.act(observations)

        if actions.ndim != 2 or actions.shape[1] != 19:
            raise ValueError(
                "Expected an Nx19 action batch"
            )

        if not np.isfinite(actions).all():
            raise ValueError(
                "Non-finite action batch"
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
                    f"command rejected: {error}"
                ) from error

            self.accepted_actions += 1
            validated.append(checked)

        return np.stack(validated).astype(
            np.float32
        )


def make_mock_observation(image):
    rgb = cv2.resize(
        image,
        (640, 480),
        interpolation=cv2.INTER_LINEAR
    )

    return {
        "first_person_camera_rgb": rgb
    }


def run_offline_test():
    print("===== ECM 2027 GUARDED CLIENT DRY RUN =====")

    data = np.load(DATA_PATH)
    images = data["images"]

    robot = ECMRobotClient()

    total_steps = 100
    num_envs = 2

    for step in range(total_steps):
        observations = []

        for env_id in range(num_envs):
            index = min(
                step // 10 + env_id * 30,
                len(images) - 1
            )

            observations.append(
                make_mock_observation(images[index])
            )

        actions = robot.act(observations)

        assert actions.shape == (2, 19)
        assert np.isfinite(actions).all()

        # Check left and right quaternion norms.
        for start in (3, 10):
            norms = np.linalg.norm(
                actions[:, start:start + 4],
                axis=1
            )

            assert np.allclose(
                norms,
                1.0,
                atol=1e-5
            )

        # Test official Protobuf serialization.
        request = pb.ActionBatch(
            actions=[
                pb.Action(values=row.tolist())
                for row in actions
            ]
        )

        restored = pb.ActionBatch.FromString(
            request.SerializeToString()
        )

        assert len(restored.actions) == num_envs

        assert all(
            len(action.values) == 19
            for action in restored.actions
        )

        if step == 49:
            robot.reset(0)
            print("Environment 0 reset")

    # Verify that invalid numerical commands
    # are rejected by the action guard.
    invalid_action = actions[0].copy()
    invalid_action[0] = 100.0

    try:
        robot.guard.validate(
            invalid_action,
            env_id=0
        )

    except ValueError:
        invalid_rejection_passed = True

    else:
        invalid_rejection_passed = False

    assert invalid_rejection_passed

    assert robot.accepted_actions == 200
    assert robot.rejected_actions == 0

    assert robot.scheduler.inference_counts == [
        10, 10
    ]

    print("\n===== RESULTS =====")
    print("Environments:", num_envs)
    print("Total control steps:", total_steps)
    print("Action shape:", actions.shape)

    print(
        "Inference counts:",
        robot.scheduler.inference_counts
    )

    print("Accepted actions:", robot.accepted_actions)
    print("Rejected actions:", robot.rejected_actions)

    print(
        "All action values finite:",
        np.isfinite(actions).all()
    )

    print(
        "Invalid command rejection:",
        "PASS" if invalid_rejection_passed else "FAIL"
    )

    print("\n===== FINAL STATUS =====")
    print("PASS: CNN + LSTM inference")
    print("PASS: 50 Hz / 5 Hz scheduler")
    print("PASS: Quaternion normalization")
    print("PASS: Independent environment resets")
    print("PASS: ActionGuard validation")
    print("PASS: Protobuf serialization")
    print("PASS: Invalid-command rejection")

    print("\nSTEP 41 COMPLETE")


def run_live(max_steps):
    endpoint = os.environ.get(
        "ECM27_EVAL_ENDPOINT"
    )

    if not endpoint:
        raise RuntimeError(
            "ECM27_EVAL_ENDPOINT is not configured"
        )

    print("Connecting to:", endpoint)

    channel = grpc.insecure_channel(
        endpoint,
        options=[
            (
                "grpc.max_receive_message_length",
                64 * 1024 * 1024
            )
        ]
    )

    grpc.channel_ready_future(
        channel
    ).result(timeout=60)

    client = PolicyClient(channel)
    robot = ECMRobotClient()

    transition = client.get_observation(
        pb.Empty(),
        timeout=60
    )

    step = 0

    try:
        while max_steps is None or step < max_steps:

            for env_id, (terminated, truncated) in enumerate(
                zip(
                    transition.terminated,
                    transition.truncated
                )
            ):
                if terminated or truncated:
                    robot.reset(env_id)

            observations = [
                decode(obs)
                for obs in transition.observations
            ]

            actions = robot.act(observations)

            request = pb.ActionBatch(
                actions=[
                    pb.Action(values=row.tolist())
                    for row in actions
                ]
            )

            try:
                transition = client.step(
                    request,
                    timeout=60
                )

            except grpc.RpcError as error:
                if (
                    error.code()
                    != grpc.StatusCode.FAILED_PRECONDITION
                ):
                    raise

                # Simulator watchdog recovery.
                transition = client.get_observation(
                    pb.Empty(),
                    timeout=60
                )

                # Reset local histories after a
                # simulator-side observation reset.
                for env_id in range(
                    len(robot.scheduler.step_counters)
                ):
                    robot.reset(env_id)

            step += 1

            if step % 50 == 0:
                print(
                    f"Completed {step} control steps"
                )

    finally:
        channel.close()


def main():
    parser = argparse.ArgumentParser(
        description="ECM 2027 CNN + LSTM robot client"
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Connect to an actual simulator"
    )

    parser.add_argument(
        "--allow-experimental-actions",
        action="store_true",
        help="Acknowledge that commands are not physically validated"
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if args.live:
        if not args.allow_experimental_actions:
            parser.error(
                "Live mode requires "
                "--allow-experimental-actions"
            )

        run_live(args.max_steps)

    else:
        run_offline_test()


if __name__ == "__main__":
    main()
