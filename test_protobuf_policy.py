
import numpy as np
import cv2

from robofinals.distributed import policy_v1_pb2 as pb
from examples.policy_docker.example_policy import decode
from ecm_policy import ECMPolicy

MODEL = "models/robotics_aware_lstm.pt"

data = np.load(
    "training_data/open_chamber/opening_dataset.npz"
)

policy = ECMPolicy(MODEL)


def make_protobuf_observation(image):
    # Our saved images are 120 x 160 RGB.
    # Upscaling is only for testing protocol shapes.
    rgb = cv2.resize(image, (640, 480))

    left = np.zeros((224, 224, 3), dtype=np.uint8)
    right = np.zeros((224, 224, 3), dtype=np.uint8)

    def float_bytes(values):
        return np.asarray(
            values, dtype="<f4"
        ).tobytes()

    return pb.Observation(
        first_person_camera_rgb=rgb.tobytes(),
        left_hand_camera_rgb=left.tobytes(),
        right_hand_camera_rgb=right.tobytes(),
        actions=float_bytes(np.zeros(19)),
        joint_pos=float_bytes(np.zeros(77)),
        joint_vel=float_bytes(np.zeros(77)),
        eef_pos=float_bytes(np.zeros((2, 3))),
        eef_quat=float_bytes(
            [[0, 0, 0, 1], [0, 0, 0, 1]]
        ),
        gripper_pos=float_bytes(np.zeros(2))
    )


print("===== ECM 2027 PROTOBUF TEST =====")

for step in range(20):
    raw_observations = [
        make_protobuf_observation(data["images"][step]),
        make_protobuf_observation(data["images"][step + 30])
    ]

    # Test binary Protobuf serialization
    raw_observations = [
        pb.Observation.FromString(
            obs.SerializeToString()
        )
        for obs in raw_observations
    ]

    # Official example decoder
    observations = [
        decode(obs) for obs in raw_observations
    ]

    actions = policy.act(observations)

    assert actions.shape == (2, 19)
    assert np.isfinite(actions).all()

    # Construct official ActionBatch
    request = pb.ActionBatch(
        actions=[
            pb.Action(values=row.tolist())
            for row in actions
        ]
    )

    # Test serialization and deserialization
    restored = pb.ActionBatch.FromString(
        request.SerializeToString()
    )

    assert len(restored.actions) == 2
    assert all(
        len(action.values) == 19
        for action in restored.actions
    )

    if step == 9:
        policy.reset(0)
        print("Environment 0 reset")

print("\n===== RESULTS =====")
print("Environments:", len(restored.actions))
print("Action dimensions:", len(restored.actions[0].values))
print("All action values finite:", np.isfinite(actions).all())
print("Protobuf serialization: PASS")
print("Protobuf deserialization: PASS")
print("CNN + LSTM inference: PASS")
print("\nSTEP 35 COMPLETE")
