
import numpy as np


def vector3(value, name="vector"):
    result = np.asarray(value, dtype=np.float64)

    if result.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")

    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains invalid values")

    return result


def normalize_quaternion(q):
    """
    Quaternion format: [x, y, z, w]
    """
    q = np.asarray(q, dtype=np.float64)

    if q.shape != (4,):
        raise ValueError("Quaternion must have shape (4,)")

    if not np.isfinite(q).all():
        raise ValueError("Non-finite quaternion")

    norm = np.linalg.norm(q)

    if norm < 1e-8:
        raise ValueError("Zero-length quaternion")

    return q / norm


def quaternion_conjugate(q):
    q = normalize_quaternion(q)

    return np.array(
        [-q[0], -q[1], -q[2], q[3]],
        dtype=np.float64
    )


def quaternion_multiply(q1, q2):
    """
    Hamilton product, XYZW convention.

    q1 * q2 represents composition of rotations.
    """
    x1, y1, z1, w1 = normalize_quaternion(q1)
    x2, y2, z2, w2 = normalize_quaternion(q2)

    result = np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

    return normalize_quaternion(result)


def rotate_vector(q, vector):
    """
    Apply quaternion rotation to a 3D vector.
    """
    q = normalize_quaternion(q)
    v = vector3(vector)

    xyz = q[:3]
    w = q[3]

    t = 2.0 * np.cross(xyz, v)

    return v + w*t + np.cross(xyz, t)


def inverse_rotate_vector(q, vector):
    return rotate_vector(
        quaternion_conjugate(q),
        vector
    )


def world_to_robot(
    position_world,
    quaternion_world,
    robot_position_world,
    robot_quaternion_world
):
    """
    Convert an end-effector world pose
    into the robot-root reference frame.

    All quaternions use XYZW.
    """
    p_w = vector3(position_world)
    q_w = normalize_quaternion(quaternion_world)

    root_p_w = vector3(robot_position_world)
    root_q_w = normalize_quaternion(
        robot_quaternion_world
    )

    q_inv = quaternion_conjugate(root_q_w)

    p_robot = rotate_vector(
        q_inv,
        p_w - root_p_w
    )

    q_robot = quaternion_multiply(
        q_inv,
        q_w
    )

    return p_robot, q_robot


def robot_to_world(
    position_robot,
    quaternion_robot,
    robot_position_world,
    robot_quaternion_world
):
    """
    Convert a robot-root-relative pose
    into world coordinates.
    """
    p_robot = vector3(position_robot)
    q_robot = normalize_quaternion(quaternion_robot)

    root_p_w = vector3(robot_position_world)
    root_q_w = normalize_quaternion(
        robot_quaternion_world
    )

    p_world = (
        rotate_vector(root_q_w, p_robot)
        + root_p_w
    )

    q_world = quaternion_multiply(
        root_q_w,
        q_robot
    )

    return p_world, q_world


def environment_local_to_world(
    position_environment,
    environment_origin_world
):
    """
    Reverse the Galbot observation convention:

    eef_pos = target_pos_w - env_origin
    """
    return (
        vector3(position_environment)
        + vector3(environment_origin_world)
    )


def world_to_environment_local(
    position_world,
    environment_origin_world
):
    return (
        vector3(position_world)
        - vector3(environment_origin_world)
    )


def environment_local_to_robot(
    position_environment,
    quaternion_world,
    environment_origin_world,
    robot_position_world,
    robot_quaternion_world
):
    """
    Convert the observed Galbot EEF pose
    into the robot-root reference frame.

    This requires the actual robot-root pose.
    """
    position_world = environment_local_to_world(
        position_environment,
        environment_origin_world
    )

    return world_to_robot(
        position_world,
        quaternion_world,
        robot_position_world,
        robot_quaternion_world
    )


def quaternion_angle_deg(q1, q2):
    q1 = normalize_quaternion(q1)
    q2 = normalize_quaternion(q2)

    dot = abs(float(np.dot(q1, q2)))
    dot = np.clip(dot, 0.0, 1.0)

    return float(
        np.degrees(2.0 * np.arccos(dot))
    )


if __name__ == "__main__":
    print("Robot coordinate transformation utilities loaded")
    print("Quaternion convention: XYZW")
    print("No simulator actions executed")
