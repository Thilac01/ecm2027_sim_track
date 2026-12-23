import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def features(g, arm):
    r = g["states/articulation/robot/root_pose"][:]
    e = g["obs/eef_pos"][:]
    q = g["obs/joint_pos"][:]
    eq = g["obs/eef_quat"][:]
    rr = R.from_quat(r[:-1, 3:]).inv()
    pos = rr.apply(e[1:, arm] - r[:-1, :3])
    rot = (rr * R.from_quat(eq[1:, arm])).as_matrix()
    idx = [0, 5, 46, 47, 48] + [i + arm for i in [50, 53, 55, 57, 59, 61, 63]]
    return q[1:, idx].astype(float), pos, rot


def fk(q, w):
    M = np.repeat(np.eye(3)[None], len(q), 0)
    blocks = [M]
    for j, axis in enumerate(w.reshape(-1, 3)):
        M = M @ R.from_rotvec(q[:, j, None] * axis).as_matrix()
        blocks.append(M)
    return M, np.concatenate(blocks, axis=2)


def fit(arm):
    names = ["ep%d.h5" % i for i in [0, 12, 20, 35, 40, 54, 60, 75, 110, 130]]
    q, p, r = [
        np.concatenate(vals)
        for vals in zip(*(features(h5py.File(n)["data/demo_0"], arm) for n in names))
    ]
    sl = np.arange(0, len(q), 65)

    def loss(w):
        M, _ = fk(q[sl], w[:-3])
        return (M @ R.from_rotvec(w[-3:]).as_matrix() - r[sl]).ravel()

    w0 = np.zeros(39)
    w0[-3:] = R.from_matrix(r[0]).as_rotvec()
    res = least_squares(loss, w0, max_nfev=35, ftol=1e-9)
    print("fit", arm, res.cost, res.nfev, res.x.round(3), flush=True)
    w = res.x[:-3].reshape(-1, 3)
    M, F = fk(q[::4], w)
    b = np.linalg.lstsq(F.reshape(-1, F.shape[-1]), p[::4].ravel(), rcond=1e-5)[0]
    q, p, r = features(h5py.File("ep150.h5")["data/demo_0"], arm)
    M, F = fk(q, w)
    print(
        "val",
        arm,
        np.percentile(np.linalg.norm(F @ b - p, axis=1), [50, 95, 99, 100]),
        "R",
        np.percentile(
            np.linalg.norm(M @ R.from_rotvec(res.x[-3:]).as_matrix() - r, axis=(1, 2)),
            [50, 95, 99, 100],
        ),
        flush=True,
    )
    np.savez(
        "fk%d.npz" % arm,
        w=w,
        b=b.reshape(-1, 3),
        R=R.from_rotvec(res.x[-3:]).as_matrix(),
    )


if __name__ == "__main__":
    for arm in [0, 1]:
        fit(arm)
