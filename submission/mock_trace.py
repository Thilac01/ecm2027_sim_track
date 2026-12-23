"""Feed recorded robot observations to a running client. No physics or scoring."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import sys
import grpc, h5py, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import policy_v1_pb2 as pb
import policy_v1_pb2_grpc as wire
import policy as p
from selftest import valid

with h5py.File("ep150.h5") as f:
    g = f["data/demo_0/obs"]
    fields = {
        k: g[k][:].astype("<f4")
        for k in ["joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos"]
    }
    # Use the driven gripper joints in the published observation order.
    fields["gripper_pos"] = fields["joint_pos"][:, [65, 69]]
finished = Event()


class Trace(wire.PolicyServicer):
    tick = -p.HOLD
    last = bytes(19 * 4)

    def transition(self, reset=False):
        i = max(0, self.tick)
        kwargs = {k: v[i].tobytes() for k, v in fields.items()}
        o = pb.Observation(
            **kwargs,
            actions=self.last,
            first_person_camera_rgb=bytes(480 * 640 * 3),
            left_hand_camera_rgb=bytes(224 * 224 * 3),
            right_hand_camera_rgb=bytes(224 * 224 * 3),
        )
        return pb.Transition(
            observations=[o],
            terminated=[False],
            truncated=[reset],
            final_observations=[o] if reset else [],
        )

    def GetObservation(self, req, ctx):
        return self.transition()

    def Step(self, req, ctx):
        a = np.array([r.values for r in req.actions], dtype="<f4")
        assert a.shape == (1, 20)
        valid(a)
        self.last = np.r_[a[0, :16], a[0, 16:] @ p.MIX / 4].astype("<f4").tobytes()
        assert np.array_equal(a[0, 14:16], p.REF[max(0, self.tick), 14:16])
        self.tick += 1
        if self.tick == len(p.REF):
            print(
                "PASS",
                p.HOLD,
                "alignment steps and",
                self.tick,
                "trace actions, blank cameras",
                flush=True,
            )
            self.tick = -p.HOLD
            self.last = bytes(76)
            finished.set()
            return self.transition(reset=True)
        return self.transition()


srv = grpc.server(ThreadPoolExecutor(2))
wire.add_PolicyServicer_to_server(Trace(), srv)
assert srv.add_insecure_port("127.0.0.1:50173") == 50173
srv.start()
print("Listening on 127.0.0.1:50173", flush=True)
ok = finished.wait(300)
srv.stop(0).wait()
assert ok
