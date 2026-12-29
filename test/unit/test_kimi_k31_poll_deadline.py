# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The cross-GPU poll deadline (primitives.wait_deadline_start / wait_deadline_check, as used by
sampled.poll_round and mailbox.poll) on one GPU: Rank0Broadcast as a non-zero rank polls its own box
while the host publishes the round after a delay. A deadline of D seconds must wait for any publish
earlier than D and fail-stop only after D; deadline 0 never checks. Each case runs in its own process
(a fail-stop poisons the CUDA context). Needs an SM100+ GPU."""

import os
import subprocess
import sys
import textwrap
import unittest

import torch

CASE = textwrap.dedent(
    """
    import sys, time, threading
    import torch, cutlass
    from sgl_nvidia_mega.kimi_k31.sm103.draft.sampled import compile_rank0_broadcast
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream
    deadline_ns, delay_s = int(sys.argv[1]), float(sys.argv[2])
    dev = torch.device("cuda", 0)
    box = torch.full((8, 2), -1, dtype=torch.int64, device=dev)
    accept = torch.zeros(1, dtype=torch.int32, device=dev)
    bonus = torch.zeros(1, dtype=torch.int64, device=dev)
    code = compile_rank0_broadcast(8, deadline_ns)
    epoch = 1
    row = torch.tensor([[(epoch << 32) | 5, (epoch << 32) | 77]], dtype=torch.int64).pin_memory()
    torch.cuda.synchronize()
    poller, writer = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
    t0 = time.time()
    with torch.cuda.stream(poller):  # rank 1: polls its own row 0, never stores
        code(cutlass.Int64(accept.data_ptr()), cutlass.Int64(bonus.data_ptr()),
             cutlass.Int64(box.data_ptr()), cutlass.Int64(0), cutlass.Int32(1),
             cutlass.Int32(epoch), cutlass.Int32(1), stream(dev))
    time.sleep(delay_s)
    with torch.cuda.stream(writer):
        box[:1].copy_(row, non_blocking=True)
    try:
        poller.synchronize()
        ok = accept.item() == 5 and bonus.item() == 77
        print(f"RESULT done ok={ok} after {time.time() - t0:.3f}s")
    except Exception as e:
        print(f"RESULT failed after {time.time() - t0:.3f}s: {str(e).splitlines()[0][:80]}")
    """
)


def run_case(deadline_ns, delay_s):
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="0")
    r = subprocess.run(
        [sys.executable, "-c", CASE, str(deadline_ns), str(delay_s)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("RESULT")]
    return (
        lines[-1]
        if lines
        else f"RESULT crashed rc={r.returncode}: {(r.stderr or '')[-200:]}"
    )


def blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(blackwell(), "needs an SM100+ GPU")
class PollDeadline(unittest.TestCase):
    def test_a_publish_before_the_deadline_is_waited_for(self):
        for delay in (0.2, 2.0):
            got = run_case(10 * 10**9, delay)
            self.assertIn(
                "done ok=True", got, f"deadline 10 s, publish after {delay} s: {got}"
            )

    def test_the_deadline_fail_stops_after_it_expires(self):
        got = run_case(1 * 10**9, 3.0)
        # fail_stop poisons the context: the next CUDA call reports the illegal address
        self.assertTrue(
            "failed" in got
            or "ILLEGAL_ADDRESS" in got
            or "illegal memory access" in got,
            f"deadline 1 s, publish after 3 s: {got}",
        )

    def test_deadline_0_never_checks(self):
        got = run_case(0, 1.0)
        self.assertIn("done ok=True", got, f"deadline 0, publish after 1 s: {got}")


if __name__ == "__main__":
    unittest.main()
