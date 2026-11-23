
import numpy as np

from robot_frame_utils import (
    normalize_quaternion,
    quaternion_multiply,
    rotate_vector,
    world_to_robot,
    robot_to_world,
    environment_local_to_world,
    world_to_environment_local,
    environment_local_to_robot,
    quaternion_angle_deg,
)

TOL = 1e-7

print("===== ECM 2027 FRAME TRANSFORMATION TEST =====")

def assert_position(actual, expected):
    np.testing.assert_allclose(
        actual,
        expected,
        atol=TOL,
        rtol=0
    )

def assert_orientation(actual, expected):
    angle = quaternion_angle_deg(
        actual,
        expected
    )

    assert angle < 1e-4, (
        f"Orientation error: {angle} degrees"
    )

IDENTITY = np.array([0., 0., 0., 1.])

# --------------------------------------------------
# Test 1: Identity transformation
# --------------------------------------------------
p = np.array([0.4, -0.2, 0.8])

p_robot, q_robot = world_to_robot(
    p,
    IDENTITY,
    np.zeros(3),
    IDENTITY
)

assert_position(p_robot, p)
assert_orientation(q_robot, IDENTITY)

print("PASS: Identity transformation")

# --------------------------------------------------
# Test 2: Translated robot root
# --------------------------------------------------
p_robot, q_robot = world_to_robot(
    [2.5, 1.0, 0.8],
    IDENTITY,
    [2.0, 1.0, 0.0],
    IDENTITY
)

assert_position(
    p_robot,
    [0.5, 0.0, 0.8]
)

assert_orientation(q_robot, IDENTITY)

print("PASS: Robot-root translation")

# --------------------------------------------------
# Test 3: Rotated robot base (90 deg yaw)
# --------------------------------------------------
yaw = np.deg2rad(90)

q_yaw = np.array([
    0.0,
    0.0,
    np.sin(yaw/2),
    np.cos(yaw/2)
])

rotated = rotate_vector(
    q_yaw,
    [1.0, 0.0, 0.0]
)

assert_position(rotated, [0.0, 1.0, 0.0])

p_robot, q_robot = world_to_robot(
    [0.0, 1.0, 0.0],
    q_yaw,
    [0.0, 0.0, 0.0],
    q_yaw
)

assert_position(p_robot, [1.0, 0.0, 0.0])
assert_orientation(q_robot, IDENTITY)

print("PASS: 90-degree base rotation")

# --------------------------------------------------
# Test 4: Environment-origin correction
# --------------------------------------------------
env_origin = np.array([10.0, 5.0, 0.0])

p_env = np.array([0.8, -0.3, 1.1])

p_world = environment_local_to_world(
    p_env,
    env_origin
)

assert_position(p_world, [10.8, 4.7, 1.1])

restored = world_to_environment_local(
    p_world,
    env_origin
)

assert_position(restored, p_env)

print("PASS: Environment-origin correction")

# --------------------------------------------------
# Test 5: Full observation-to-robot conversion
# --------------------------------------------------
p_root, q_root = environment_local_to_robot(
    position_environment=[0.8, -0.3, 1.1],
    quaternion_world=IDENTITY,
    environment_origin_world=[10., 5., 0.],
    robot_position_world=[10.3, 4.7, 0.0],
    robot_quaternion_world=IDENTITY
)

assert_position(p_root, [0.5, 0.0, 1.1])
assert_orientation(q_root, IDENTITY)

print("PASS: Observed EEF to robot-root conversion")

# --------------------------------------------------
# Test 6: World -> robot -> world
# --------------------------------------------------
rng = np.random.default_rng(2027)

for _ in range(100):
    world_position = rng.uniform(-3, 3, 3)
    robot_position = rng.uniform(-3, 3, 3)

    world_quat = normalize_quaternion(
        rng.normal(size=4)
    )

    robot_quat = normalize_quaternion(
        rng.normal(size=4)
    )

    local_position, local_quat = world_to_robot(
        world_position,
        world_quat,
        robot_position,
        robot_quat
    )

    restored_position, restored_quat = robot_to_world(
        local_position,
        local_quat,
        robot_position,
        robot_quat
    )

    assert_position(
        restored_position,
        world_position
    )

    assert_orientation(
        restored_quat,
        world_quat
    )

print("PASS: 100 random round-trip tests")

# --------------------------------------------------
# Test 7: Quaternion sign equivalence
# --------------------------------------------------
q = normalize_quaternion([0.2, 0.3, 0.4, 0.5])

assert quaternion_angle_deg(q, -q) < 1e-4

print("PASS: Quaternion sign equivalence")

# --------------------------------------------------
# Test 8: Invalid quaternion rejection
# --------------------------------------------------
try:
    normalize_quaternion([0, 0, 0, 0])
except ValueError:
    print("PASS: Invalid quaternion rejection")
else:
    raise AssertionError(
        "Zero quaternion was not rejected"
    )

print("\n===== FINAL RESULTS =====")
print("All coordinate transformation tests passed")
print("No simulator was launched")
print("No robot actions were executed")
print("\nSTEP 47 COMPLETE")