"""No Isaac Sim required. Local RPC integration plus numerical regression."""

import math
from concurrent.futures import ThreadPoolExecutor

import client
import grpc
import numpy as np
import policy as p
import policy_v1_pb2 as pb
import policy_v1_pb2_grpc as wire


def obs():
    return pb.Observation(
        first_person_camera_rgb=bytes(480 * 640 * 3),
        left_hand_camera_rgb=bytes(224 * 224 * 3),
        right_hand_camera_rgb=bytes(224 * 224 * 3),
        actions=bytes(76),
        joint_pos=bytes(308),
        joint_vel=bytes(308),
        eef_pos=np.array(
            [[0.10098326, -0.5006734, 0.9889823], [0.69901705, -0.50067335, 0.9889821]],
            "<f4",
        ).tobytes(),
        eef_quat=np.array(
            [[0.1193, -0.0651, 0.7041, -0.697], [0.0651, -0.1193, -0.697, 0.7041]],
            "<f4",
        ).tobytes(),
        gripper_pos=bytes(8),
    )


def transition(n, done=-1, cut=-1):
    return pb.Transition(
        observations=[obs()] * n,
        terminated=[i == done for i in range(n)],
        truncated=[i == cut for i in range(n)],
        final_observations=[obs()] * n if max(done, cut) >= 0 else [],
    )


def valid(a):
    assert a.shape[1] == 20 and np.isfinite(a).all()
    assert np.max(abs(a[:, 16:])) <= 30 and np.max(abs(a[:, 16:] @ p.MIX / 4)) <= 10
    assert np.max(abs(a[:, [0, 1, 2, 7, 8, 9]])) <= 10
    assert np.isin(a[:, 14:16], [-1, 1]).all()
    for k in [3, 10]:
        assert np.allclose(np.linalg.norm(a[:, k : k + 4], axis=1), 1, atol=1e-6)


class Fake(wire.PolicyServicer):
    step = 0
    reads = 0

    def GetObservation(self, req, ctx):
        self.reads += 1
        return transition(3, cut=1 if self.reads == 2 else -1)

    def Step(self, req, ctx):
        self.step += 1
        assert len(req.actions) == 3
        valid(np.array([r.values for r in req.actions]))
        if self.step == 1:
            ctx.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED, "another request is in progress"
            )
        if self.step == 4:
            ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, "pending reset")
        return transition(3, done=0 if self.step == 3 else -1)


def main():
    valid(p.REF)
    for n in (1, 2, 27):
        tr = transition(n, cut=0)
        a, s = p.plan([p.State(1200)] * n, tr)
        valid(a)
        assert s[0].tick == 1 - p.HOLD and all(x.tick == 1201 for x in s[1:])
    for attempt in range(3):
        _, s = p.control(
            p.State(1156, retry=attempt), p.XY[1156], p.ANGLE[1156], 1.65, b""
        )
        assert s.tick == (1090 if attempt < 2 else 1157)
    # Phase advancement must be conditional, bounded and recoverable.
    for t, limit in p.SETTLE_LIMITS.items():
        err = np.array([0.08, 0.0])
        action, stalled = p.control(p.State(t), p.XY[t] + err, p.ANGLE[t], 0, b"")
        valid(action.reshape(1, -1))
        assert stalled.tick == t and stalled.settle == 1
        _, aligned = p.control(stalled, p.XY[t], p.ANGLE[t], 0, b"")
        assert aligned.tick == t + 1 and aligned.settle == 0
        _, capped = p.control(p.State(t, settle=limit), p.XY[t] + err, p.ANGLE[t], 0, b"")
        assert capped.tick == t + 1 and capped.settle == 0
    print("PASS bounded phase settling and immediate recovery")
    im = np.zeros((480, 640, 3), np.uint8)
    im[380:397, 310:335] = [195, 235, 225]
    assert np.allclose(p.detect(im.tobytes()), [0.37, -0.5])
    assert p.detect(bytes(im.size)) is None
    # Kinematic perturbations, no contact or physics model.
    worst = 0
    for dx in [-0.1, 0, 0.1]:
        for dy in [-0.1, 0, 0.1]:
            for da in [-math.pi / 18, 0, math.pi / 18]:
                x = p.XY[0] + [dx, dy]
                angle = p.ANGLE[0] + da
                state = p.State()
                for _ in range(p.HOLD):
                    a, state = p.control(state, x, angle, 0, b"")
                    vx, vy, w = a[16:] @ p.MIX / 4
                    x += 0.02 * p.planar([vx, vy], angle)
                    angle += 0.02 * w
                worst = max(worst, np.linalg.norm(p.XY[0] - x), abs(p.ANGLE[0] - angle))
    assert worst < 0.001
    print(
        "PASS 27 planar start offsets, 1/2/27 slots, gripper retry, camera mask and action limits"
    )
    f = Fake()
    server = grpc.server(ThreadPoolExecutor(2))
    wire.add_PolicyServicer_to_server(f, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        states = client.run(f"127.0.0.1:{port}", limit=5)
        assert [s.tick + p.HOLD for s in states] == [3, 3, 5]
        assert f.reads == 2 and f.step == 7
    finally:
        server.stop(0).wait()
    print("PASS loopback gRPC, busy rejection, timeout recovery and independent resets")


if __name__ == "__main__":
    main()
