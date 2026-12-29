"""ECM 2027 simulation policy. The only runtime inputs are public observations."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

with np.load(Path(__file__).with_name("model.npz"), allow_pickle=False) as d:
    REF, XY, ANGLE, SPONGE, W, B, HOME = (
        d[k] for k in ("ref", "xy", "angle", "sponge", "w", "b", "R")
    )
HOLD = 85
# Bounded, per-environment settling before the first approach and three pickup phases.
# No score, hidden object pose, or simulator state is used.
SETTLE_LIMITS = {0: 120, 609: 25, 969: 25, 3444: 25}
INDEX = np.array(
    [
        [0, 5, 46, 47, 48, 50, 53, 55, 57, 59, 61, 63],
        [0, 5, 46, 47, 48, 51, 54, 56, 58, 60, 62, 64],
    ]
)
# The four legacy values encode three body-frame velocities. Preserve the
# original unsmoothed control path and add the inverse-mixed correction.
MIX = np.array([[1, -1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1]], float)


def skew(x):
    a, b, c = np.moveaxis(x, -1, 0)
    z = np.zeros_like(a)
    return np.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(x.shape[:-1] + (3, 3))


NORM = np.linalg.norm(W, axis=-1)
K = skew(W / NORM[..., None])
K2 = K @ K
I = np.eye(3)


def estimate(q, pos, quat):
    """Batched product of exponentials for both arms, then world T root."""
    t = (q[:, INDEX] * NORM)[..., None, None]
    factors = I + np.sin(t) * K + (1 - np.cos(t)) * K2
    M = np.broadcast_to(I, (len(q), 2, 3, 3))
    p = B[:, 0]
    for j in range(12):
        M = M @ factors[:, :, j]
        p = p + (M @ B[:, j + 1, :, None])[..., 0]
    n = np.linalg.norm(quat, axis=-1, keepdims=True)
    if (n < 1e-6).any():
        raise ValueError("invalid observed wrist rotation")
    unit = quat / n
    S = skew(unit[..., :3])
    ee = I + 2 * (unit[..., 3:, None] * S + S @ S)
    base = ee @ (M @ HOME).swapaxes(-1, -2)
    translation = (pos - (base @ p[..., None])[..., 0]).mean(1)
    rot = base.mean(1)
    return translation[:, :2], np.arctan2(rot[:, 1, 0], rot[:, 0, 0])


def detect(frame):
    """Find the pale green sponge at the aligned start, with a reject option."""
    if len(frame) != 480 * 640 * 3:
        return None
    roi = np.frombuffer(frame, np.uint8).reshape(480, 640, 3)[347:430, 275:368]
    r, g, b = roi.astype(np.int16).transpose(2, 0, 1)
    v, u = np.where((g - r > 12) & (b - r > 9) & (g >= b - 4) & (r > 145))
    if not 110 <= len(u) <= 1050:
        return None
    x, y = np.median(u), np.median(v)
    near = (np.abs(u - x) < 22) & (np.abs(v - y) < 20)
    if near.mean() < 0.8 or np.std(u[near]) < 3 or np.std(v[near]) < 2:
        return None
    # Approximate tabletop projection at the anchor, metres per pixel.
    return np.clip(
        [0.37 + 0.0036 * (x + 275 - 322), -0.50 - 0.0052 * (y + 347 - 388)],
        [0.32, -0.55],
        [0.42, -0.45],
    )


def planar(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def turn(q, angle):
    x, y, z, w = q
    c, s = math.cos(angle * 0.5), math.sin(angle * 0.5)
    return [c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z]


@dataclass(frozen=True)
class State:
    tick: int = -HOLD
    sightings: tuple = ()
    retry: int = 0
    settle: int = 0


def control(state, xy, angle, grip, image):
    t = state.tick
    i = max(0, min(t, len(REF) - 1))
    a = REF[i].astype(float)
    delta = XY[i] - xy
    da = math.remainder(ANGLE[i] - angle, 2 * math.pi)
    shift = planar(delta, -angle)
    if t < 0 or t >= len(REF):
        a[16:] = 0
    if t < 0:
        if (
            -25 <= t <= -1
            and t % 3 == 0
            and np.linalg.norm(delta) < 0.012
            and abs(da) < 0.018
        ):
            sample = detect(image)
            if sample is not None:
                state = replace(state, sightings=state.sightings + (tuple(sample),))
    else:
        # Correct residual planar pose error in the root-frame IK targets.
        yaw = float(np.clip(da, -0.06, 0.06))
        for k in [0, 7]:
            p = a[k : k + 2]
            change = planar(p, yaw) + shift - p
            a[k : k + 2] += np.clip(change, -0.045, 0.045)
            a[k + 3 : k + 7] = turn(a[k + 3 : k + 7], yaw)
        # Retarget only the right arm during pickup and early lift.
        if 969 < t < 1240:
            target = (
                np.median(state.sightings, axis=0)
                if len(state.sightings) >= 3
                else np.array([0.37, -0.50])
            )
            offset = target - SPONGE
            if state.retry:
                offset += np.array([[0, 0], [0.018, 0], [-0.018, 0.012]])[state.retry]
            blend = min(1.0, (t - 969) / 96, (1240 - t) / 80)
            a[7:9] += blend * planar(offset, -angle)
    limit = SETTLE_LIMITS.get(t, 0)
    pos_tol, yaw_tol = (0.018, 0.03) if t == 0 else (0.035, 0.06)
    settling = (state.settle < limit and
                (np.linalg.norm(delta) > pos_tol or abs(da) > yaw_tol))
    if settling:
        # Hold the arm target at the phase boundary while removing base
        # feedforward; continue closed-loop base and arm compensation.
        a[16:] = 0
    corr = np.clip(np.r_[6 * shift, 6 * da], [-0.35, -0.35, -0.55], [0.35, 0.35, 0.55])
    a[16:] += MIX @ corr
    for k in (3, 10):
        a[k : k + 4] /= np.linalg.norm(a[k : k + 4])
    nxt = replace(state, tick=t if settling else t + 1,
                  settle=state.settle + 1 if settling else 0)
    # Empty full closure differs from the partial closure in a sponge grasp.
    if t == 1156 and grip > 1.48 and state.retry < 2:
        nxt = replace(state, tick=1090, retry=state.retry + 1)
    return a, nxt


def fields(obs, field, shape):
    return np.stack(
        [np.frombuffer(getattr(o, field), "<f4").reshape(shape) for o in obs]
    ).astype(float)


def plan(previous, tr):
    """Return proposed state. The client commits it only after an accepted Step."""
    obs = tr.observations
    n = len(obs)
    if not 1 <= n <= 27 or len(tr.terminated) != n or len(tr.truncated) != n:
        raise ValueError("inconsistent transition")
    q = fields(obs, "joint_pos", (77,))
    pos = fields(obs, "eef_pos", (2, 3))
    quat = fields(obs, "eef_quat", (2, 4))
    grip = fields(obs, "gripper_pos", (2,))
    if not all(np.isfinite(x).all() for x in (q, pos, quat, grip)):
        raise ValueError("nonfinite observation")
    xy, yaw = estimate(q, pos, quat)
    rows = []
    proposed = []
    for i, o in enumerate(obs):
        reset = len(previous) != n or tr.terminated[i] or tr.truncated[i]
        state = State() if reset else previous[i]
        row, new = control(
            state,
            xy[i],
            yaw[i],
            grip[i, 1],
            o.first_person_camera_rgb if state.tick < 0 else b"",
        )
        rows.append(row)
        proposed.append(new)
    a = np.array(rows, dtype="<f4")
    if (
        not np.isfinite(a).all()
        or np.max(abs(a[:, 16:])) > 30
        or np.max(abs(a[:, 16:] @ MIX / 4)) > 10
        or np.max(abs(a[:, [0, 1, 2, 7, 8, 9]])) > 10
    ):
        raise ValueError("invalid command")
    return a, proposed
