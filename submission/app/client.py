"""No incoming port. Run until the simulator stops the policy."""

import os
import sys
import time

import grpc
import policy_v1_pb2 as pb
from policy import plan
from policy_v1_pb2_grpc import PolicyStub


def rpc(call, req, step=False):
    for i in range(4):
        try:
            return call(req, timeout=18000)
        except grpc.RpcError as e:
            safe = (
                (
                    e.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                    and e.details() == "another request is in progress"
                )
                if step
                else (
                    e.code()
                    in (
                        grpc.StatusCode.RESOURCE_EXHAUSTED,
                        grpc.StatusCode.UNAVAILABLE,
                        grpc.StatusCode.DEADLINE_EXCEEDED,
                    )
                )
            )
            if not safe or i == 3:
                raise
            time.sleep(0.1 * 2**i)


def run(endpoint, limit=None):
    options = [
        ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ("grpc.enable_retries", 0),
    ]
    with grpc.insecure_channel(endpoint, options=options) as channel:
        grpc.channel_ready_future(channel).result(timeout=18000)
        stub = PolicyStub(channel)
        tr = rpc(stub.GetObservation, pb.Empty())
        state = []
        accepted = 0
        while limit is None or accepted < limit:
            rows, nxt = plan(state, tr)
            msg = pb.ActionBatch(actions=[pb.Action(values=a) for a in rows])
            try:
                tr = rpc(stub.Step, msg, True)
            except grpc.RpcError as e:
                if e.code() != grpc.StatusCode.FAILED_PRECONDITION:
                    raise
                # A pending watchdog reset rejected the batch before execution.
                # Retain resets already reported for other slots in this transition.
                from policy import State

                state = [
                    State()
                    if i >= len(state) or tr.terminated[i] or tr.truncated[i]
                    else state[i]
                    for i in range(len(tr.observations))
                ]
                tr = rpc(stub.GetObservation, pb.Empty())
                continue
            state = nxt
            accepted += 1
        return state


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        import selftest

        selftest.main()
    else:
        endpoint = os.environ.get("ECM27_EVAL_ENDPOINT")
        if not endpoint:
            sys.exit("Set ECM27_EVAL_ENDPOINT to evaluator host:port")
        run(endpoint)
