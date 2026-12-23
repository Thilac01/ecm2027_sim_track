"""Offline correspondence against public traces. This cannot evaluate contact."""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import policy as p

with h5py.File("ep150.h5") as file:
    g = file["data/demo_0"]
    xy, yaw = p.estimate(
        g["obs/joint_pos"][:], g["obs/eef_pos"][:], g["obs/eef_quat"][:]
    )
    grip = g["obs/gripper_pos"][:, 1]
    delta = np.linalg.norm(xy - p.XY, axis=1)
    dyaw = np.abs(np.angle(np.exp(1j * (yaw - p.ANGLE))))
    print("base position error m", np.percentile(delta, [50, 99, 100]))
    print("heading error rad", np.percentile(dyaw, [50, 99, 100]))
    assert delta.max() < 0.001 and dyaw.max() < 0.001
    state = p.State(0, (tuple(p.SPONGE),) * 3)
    rows = []
    for i in range(len(p.REF)):
        row, state = p.control(state, xy[i], yaw[i], grip[i], b"")
        rows.append(row)
    a = np.stack(rows)
    assert state.tick == len(p.REF) and state.retry == 0
    assert np.allclose(a, p.REF, atol=1e-4)
    print("max action discrepancy with known sponge location", np.abs(a - p.REF).max())
    print("right grip transitions", np.where(np.diff(a[:, 15]))[0] + 1)
    assert np.count_nonzero(np.diff(a[:, 15])) == 6
    assert np.isfinite(a).all() and abs(a[:, 16:] @ p.MIX / 4).max() < 10
    print("trace OK", len(a))
