"""Compile a state feedback reference from the official successful HDF5 recording."""

from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

out = Path(__file__).resolve().parent / "app" / "model.npz"
with h5py.File("ep150.h5") as f:
    g = f["data/demo_0"]
    assert bool(g.attrs["success"])
    a = g["actions"][:].astype(float)
    r = np.vstack(
        (
            g["initial_state/articulation/robot/root_pose"][:],
            g["states/articulation/robot/root_pose"][:-1],
        )
    )
    xy = r[:, :2]
    angle = Rotation.from_quat(r[:, 3:]).as_euler("xyz")[:, 2]
    start = g["states/rigid_object/spongebody/root_pose"][60, :2]
for col in [3, 10]:
    quat = a[:, col : col + 4]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    for i in range(1, len(a)):
        if quat[i] @ quat[i - 1] < 0:
            quat[i] *= -1
fk = [np.load("fk%d.npz" % i) for i in (0, 1)]
params = {k: np.stack([d[k] for d in fk]) for k in ("w", "b", "R")}
np.savez_compressed(out, ref=a.astype("f4"), xy=xy, angle=angle, sponge=start, **params)
print("Compiled", len(a), "control steps to", out)
