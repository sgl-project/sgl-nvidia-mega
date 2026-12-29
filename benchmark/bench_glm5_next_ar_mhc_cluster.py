#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash (glm5_next, SM103) cluster AR+mHC boundary: exactness, fuzz and latency.

One process per GPU. TP4 on one tray:

    torchrun --standalone --nproc-per-node 4 benchmark/bench_glm5_next_ar_mhc_cluster.py

TP8 on two trays (one task per GPU; RANK / WORLD_SIZE / LOCAL_RANK / MASTER_ADDR / MASTER_PORT set by the
launcher, MNNVL fabric memory and SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER=1):

    srun -N2 --ntasks-per-node=4 ... python3 benchmark/bench_glm5_next_ar_mhc_cluster.py

Each arm runs a chain of n boundaries (residual / post / comb chained, a distinct hc_fn per position) in one of
the three boundary modes (0 plain partial, 2 deferred FP32 partial + shared, 1 deferred MoE finalize):

  k1   stock kernel (KERNEL 1; at TP8 the MNNVL TP8 kernel) at splits_k 32, the reference
  k16  stock kernel at splits_k 16 (TP8 only; the default split at M <= 12, a different accumulation order)
  pc   cluster kernel on <= 6-row pieces (the reference above 7 rows, where the multi-row kernel runs)
  c    cluster kernel, early PDL trigger (flags 2)
  cu   + PUSH tail (flags 6)
  cx   + XFIRST (flags 518)
  ct   + parallel tail (flags 1542)
  cxd / ctd   cx / ct with deferred Sinkhorn (raw comb; the next boundary finishes it)

Exactness: every cluster arm == the reference, bitwise, on res, x_normed, post and comb of every position.
Fuzz (cx, ct, cxd, ctd): eager runs with random per-rank delays and a side-stream GEMM load, and CUDA graph
replays with baked random delays; every check bitwise against the arm's own undisturbed result.
Latency: CUDA graph slope over (n2 - n1) boundaries, max over ranks, median of reps.
The parallel lane poll is a build option: run once more with SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL=1.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import traceback
from types import SimpleNamespace

import torch
import torch.distributed as dist

HID = 4096
_RANK = 0
_OUT = None
_T0 = time.time()

# arm -> (cluster enabled, cluster flags, deferred Sinkhorn)
CLUSTER_ARMS = {
    "pc": (1, 2, False),
    "c": (1, 2, False),
    "cu": (1, 6, False),
    "cx": (1, 518, False),
    "ct": (1, 1542, False),
    "cxd": (1, 518, True),
    "ctd": (1, 1542, True),
}
FUZZ_ARMS = ("cx", "ct", "cxd", "ctd")


def emit(section, **rec):
    rec = {"bench": section, "rank": _RANK, "t": round(time.time() - _T0, 1), **rec}
    line = json.dumps(rec, default=str)
    if _RANK == 0 or section in ("fuzz", "error"):
        print(line, flush=True)
    if _OUT is not None:
        _OUT.write(line + "\n")
        _OUT.flush()


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def gtime(g, reps):
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def delay(ns):
    if ns > 0:
        torch.cuda._sleep(int(ns * 2))  # ~2 GHz SM clock


def n_bad(x, y):
    bad = 0
    for u, v in zip(x, y):
        ui = u.view(torch.int16) if u.dtype == torch.bfloat16 else u.view(torch.int32)
        vi = v.view(torch.int16) if v.dtype == torch.bfloat16 else v.view(torch.int32)
        bad += int(not torch.equal(ui, vi))
    return bad


def run(args):
    from sgl_nvidia_mega.glm5_next.sm103.mhc import api as mhc

    tp = dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    gloo = dist.new_group(ranks=list(range(tp)), backend="gloo")
    world = dist.new_group(ranks=list(range(tp)))

    def barrier():
        dist.barrier(group=gloo)

    grp = SimpleNamespace(
        world_size=tp, rank_in_group=_RANK, cpu_group=gloo, device_group=world
    )
    rt = mhc.init_oneshot_ar_mhc_runtime(grp, deadline_s=args.deadline_s)
    if tp == 8:
        assert rt.is_tp8 and rt.tp8_cluster, "TP8 cluster path did not come up"
        S, C, ring_cl, steps_cl = rt.ext, rt.ext_cl, rt.ring_cl, rt.row_steps_cl
    else:
        S = C = rt.ext
        ring_cl, steps_cl = rt.ring_id, rt.row_steps
    cl0 = list(C.set_ar_mhc_cluster_mode(1, 2, 8, tp))
    rpc = list(C.set_ar_mhc_cluster_rpc(args.rpc_max_m))
    emit(
        "env",
        tp=tp,
        mega=mhc.__file__,
        cluster=cl0,
        rpc=rpc,
        host=os.uname().nodename,
        parallel_poll=os.environ.get("SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL", "0"),
        name=torch.cuda.get_device_properties(dev).name,
    )

    L = args.sets
    eps = (1e-6, 1e-6, 1e-5, mhc.ONESHOT_AR_MHC_POST_MULT)
    g = torch.Generator(device=dev)
    g.manual_seed(1234)  # weights replicated on every rank
    hc_fn = [torch.randn(24, 4 * HID, device=dev, generator=g) * 0.02 for _ in range(L)]
    hc_scale = torch.tensor([0.9, 1.1, 1.3], device=dev)
    hc_base = torch.randn(24, device=dev, generator=g) * 0.3
    norm_w = [
        (1.0 + 0.1 * torch.randn(HID, device=dev, generator=g)).to(torch.bfloat16)
        for _ in range(L)
    ]

    for mode in args.modes:
        for M in args.ms:
            NP = max(args.n2, args.nexact)
            gm = torch.Generator(device=dev)
            gm.manual_seed(4321 + M)
            res0 = torch.randn(M, 4 * HID, device=dev, generator=gm).to(torch.bfloat16)
            post0 = 0.5 + torch.rand(M, 4, device=dev, generator=gm) * 1.5
            pc_ = torch.rand(M, 4, 4, device=dev, generator=gm) + 0.05
            comb0 = (pc_ / pc_.sum(-1, keepdim=True)).reshape(M, 16).contiguous()
            gr = torch.Generator(device=dev)
            gr.manual_seed(99 + _RANK + 17 * M)  # per-rank partials
            xl = [
                (torch.randn(M, HID, device=dev, generator=gr) * 0.5).to(torch.bfloat16)
                for _ in range(L)
            ]
            sh = (torch.randn(M, HID, device=dev, generator=gr) * 0.3).to(
                torch.bfloat16
            )
            f32src = [
                torch.randn(M, HID, device=dev, generator=gr) * 0.5 for _ in range(L)
            ]
            f32 = [torch.zeros(M, HID, device=dev) for _ in range(NP)]
            routed = (torch.randn(M * 8, HID, device=dev, generator=gr) * 0.5).to(
                torch.bfloat16
            )
            perm = (
                torch.arange(M * 8, device=dev, dtype=torch.int32)
                .reshape(M, 8)
                .contiguous()
            )
            perm[:, 7] = -1
            ew = torch.rand(M, 8, device=dev, generator=gr).contiguous()
            res = [
                torch.empty(M, 4 * HID, device=dev, dtype=torch.bfloat16)
                for _ in range(NP)
            ]
            xn = [
                torch.empty(M, HID, device=dev, dtype=torch.bfloat16) for _ in range(NP)
            ]
            npost = [torch.empty(M, 4, device=dev) for _ in range(NP)]
            ncomb = [torch.empty(M, 16, device=dev) for _ in range(NP)]

            def refill(n):
                if mode == 2:
                    for i in range(n):
                        f32[i].copy_(f32src[i % L])

            def call(arm, i, lo, hi):
                rin = res0 if i == 0 else res[i - 1]
                pp = post0 if i == 0 else npost[i - 1]
                cc = comb0 if i == 0 else ncomb[i - 1]
                s = i % L
                r = slice(lo, hi)
                mid = (
                    rin[r],
                    pp[r],
                    cc[r],
                    hc_fn[s],
                    hc_scale,
                    hc_base,
                    norm_w[s],
                    res[i][r],
                    xn[i][r],
                    npost[i][r],
                    ncomb[i][r],
                    rt.part_ws,
                    rt.tickets,
                )
                if arm in ("k1", "k16"):
                    sk = 16 if arm == "k16" else 32
                    tail = mid + (rt.row_steps, *eps, sk, True, rt.deadline_ns)
                    if tp == 8:
                        fns = (
                            S.oneshot_tp8_ar_mhc_run,
                            S.oneshot_tp8_deferred_moe_ar_mhc_run,
                            S.oneshot_tp8_deferred_fp32_ar_mhc_run,
                        )
                        head = (rt.ring_id, rt.tp8_mode)
                    else:
                        fns = (
                            S.oneshot_ar_mhc_run,
                            S.oneshot_deferred_moe_ar_mhc_run,
                            S.oneshot_deferred_fp32_ar_mhc_run,
                        )
                        head = (rt.ring_id,)
                else:
                    if CLUSTER_ARMS[arm][2]:
                        C.set_ar_mhc_next_comb_flags((1 if i > 0 else 0) | 2)
                    tail = mid + (steps_cl, *eps, 0, True, rt.deadline_ns)
                    fns = (
                        C.oneshot_ar_mhc_run,
                        C.oneshot_deferred_moe_ar_mhc_run,
                        C.oneshot_deferred_fp32_ar_mhc_run,
                    )
                    head = (ring_cl,)
                if mode == 0:
                    fns[0](*head, xl[s][r], *tail)
                elif mode == 2:
                    fns[2](*head, f32[i][r], sh[r], *tail)
                else:
                    fns[1](*head, routed, ew[r], perm[r], sh[r], *tail)

            def chain(arm, n, delays=None):
                for i in range(n):
                    if delays is not None:
                        delay(delays[i])
                    if arm == "pc":
                        for lo in range(0, M, 6):
                            call(arm, i, lo, min(M, lo + 6))
                    else:
                        call(arm, i, 0, M)

            def setarm(arm):
                if arm in CLUSTER_ARMS:
                    on, flags, _ = CLUSTER_ARMS[arm]
                    C.set_ar_mhc_cluster_mode(on, flags, 8, -1)
                elif tp != 8:
                    C.set_ar_mhc_cluster_mode(0, 2, 8, -1)

            def snap(arm, n):
                out = []
                for i in range(n):
                    c = ncomb[i].clone()
                    if arm in CLUSTER_ARMS and CLUSTER_ARMS[arm][2]:
                        C.finalize_raw_comb(ncomb[i], c, eps[1])
                    out += [res[i].clone(), xn[i].clone(), npost[i].clone(), c]
                return out

            ref_arm = "k1" if M <= 7 else "pc"
            arms = [a for a in args.arms if a != "k16" or tp == 8]
            if ref_arm not in arms:
                arms = [ref_arm] + arms
            ne = args.nexact
            snaps = {}
            for arm in arms:
                setarm(arm)
                refill(ne)
                barrier()
                chain(arm, ne)
                torch.cuda.synchronize()
                snaps[arm] = snap(arm, ne)
            ref = snaps[ref_arm]
            routes = {}
            for a in arms:
                setarm(a)
                routes[a] = int(C.ar_mhc_cluster_rpc_for(M, tp, True))
            emit(
                "exact",
                tp=tp,
                m=M,
                mode=mode,
                ref=ref_arm,
                tensors=4 * ne,
                rpc_route=routes,
                n_bad_tensors={a: n_bad(snaps[a], ref) for a in snaps},
            )

            rnd = random.Random(7 + _RANK + 31 * M + 97 * mode)
            side = torch.cuda.Stream()
            sa = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)
            sb = torch.randn(4096, 4096, device=dev).to(torch.bfloat16)
            sc = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)
            for arm in [
                a
                for a in FUZZ_ARMS
                if a in arms and args.fuzz_eager + args.fuzz_graph > 0
            ]:
                r_ref = snaps[arm]
                setarm(arm)
                nb_e = 0
                for k in range(args.fuzz_eager):
                    refill(ne)
                    barrier()
                    if k % 2 == 1:
                        side.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(side):
                            for _ in range(rnd.choice([1, 4, 16])):
                                torch.mm(sa, sb, out=sc)
                    chain(
                        arm,
                        ne,
                        [rnd.choice([0, 0, 500, 2000, 8000, 30000]) for _ in range(ne)],
                    )
                    torch.cuda.synchronize()
                    nb_e += int(n_bad(snap(arm, ne), r_ref) > 0)
                nb_g, nrep = 0, 0
                for _ in range(3):
                    dl = [rnd.choice([0, 0, 1000, 5000, 20000]) for _ in range(ne)]
                    barrier()
                    gg = capture(lambda: chain(arm, ne, dl))
                    for k in range(args.fuzz_graph // 3):
                        refill(ne)
                        gg.replay()
                        nrep += 1
                        if k % args.fuzz_check == 0 or k == args.fuzz_graph // 3 - 1:
                            torch.cuda.synchronize()
                            nb_g += int(n_bad(snap(arm, ne), r_ref) > 0)
                    torch.cuda.synchronize()
                    del gg
                emit(
                    "fuzz",
                    tp=tp,
                    m=M,
                    mode=mode,
                    arm=arm,
                    eager=args.fuzz_eager,
                    eager_bad=nb_e,
                    graph_replays=nrep,
                    graph_bad_checks=nb_g,
                )

            if args.no_time:
                continue
            tt = {}
            for _ in range(args.rounds):
                for arm in arms:
                    setarm(arm)
                    barrier()
                    g1 = capture(lambda: chain(arm, args.n1))
                    barrier()
                    g2 = capture(lambda: chain(arm, args.n2))
                    barrier()
                    t1 = gtime(g1, args.reps)
                    barrier()
                    t2 = gtime(g2, args.reps)
                    us = (t2 - t1) * 1e3 / (args.n2 - args.n1)
                    allr = [None] * tp
                    dist.all_gather_object(allr, round(us, 3), group=gloo)
                    tt.setdefault(arm, []).append(max(allr))
                    del g1, g2
            summ = {k: round(sum(v) / len(v), 3) for k, v in tt.items()}
            base = summ.get("cx")
            emit(
                "time",
                tp=tp,
                m=M,
                mode=mode,
                us_per_boundary=summ,
                rounds=tt,
                delta_vs_cx={k: round(v - base, 3) for k, v in summ.items()}
                if base
                else None,
            )
    C.set_ar_mhc_cluster_mode(cl0[0], cl0[1], -1, -1)


def main():
    global _RANK, _OUT
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ms", type=lambda s: [int(x) for x in s.split(",")], default=[1, 6, 12, 18]
    )
    ap.add_argument(
        "--modes", type=lambda s: [int(x) for x in s.split(",")], default=[0, 2, 1]
    )
    ap.add_argument(
        "--arms",
        type=lambda s: s.split(","),
        default=["k1", "k16", "c", "cu", "cx", "ct", "cxd", "ctd"],
    )
    ap.add_argument("--rpc-max-m", type=int, default=28)
    ap.add_argument("--sets", type=int, default=24)
    ap.add_argument("--n1", type=int, default=8)
    ap.add_argument("--n2", type=int, default=24)
    ap.add_argument("--nexact", type=int, default=24)
    ap.add_argument("--reps", type=int, default=21)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--fuzz-graph", type=int, default=150)
    ap.add_argument("--fuzz-check", type=int, default=10)
    ap.add_argument("--fuzz-eager", type=int, default=10)
    ap.add_argument("--deadline-s", type=float, default=20.0)
    ap.add_argument("--no-time", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    _RANK = dist.get_rank()
    os.makedirs(args.out_dir, exist_ok=True)
    _OUT = open(os.path.join(args.out_dir, f"ar_mhc_cluster.rank{_RANK}.jsonl"), "w")
    try:
        run(args)
    except Exception:  # noqa: BLE001
        emit("error", tb=traceback.format_exc())
        raise
    finally:
        _OUT.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
