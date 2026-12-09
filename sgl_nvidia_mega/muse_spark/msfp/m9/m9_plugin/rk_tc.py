"""MEGA-9 RK-TC: TF32 tensor-core router logits ``out[T, 256] = x[T, 8192] @ w[256, 8192]^T`` for 1 <= T <= 64 in one
launch: sglang's vendored tcgen05 low-M split-K GEMM (kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py,
FlashInfer PR #4266; in-kernel cluster split-K, peers push FP32 partials to rank 0 through DSMEM) patched at import
for FP32 operands read as TF32 by the MMA (A/B smem bytes 4, operands recast to TFloat32, M cap 64).

Served today: cuBLAS TF32 (cutlass_80 s1688 split-K + splitKreduce, two launches). Numerics: same operand class (TF32
products, FP32 accumulation); summation order differs (Q2); deterministic (fixed peer order).
Cold-L2 bench (24 weight copies, graph replay, 1 GPU, MEGA-9 bench5): T 8 / 16 / 32 / 64 = 3.25 / 4.14 / 5.20 / 5.98 us
vs cuBLAS 7.61 / 8.41 / 8.62 / 8.76 us; max abs err vs FP64 equals cuBLAS TF32's (~1e-3 on unit-RMS inputs).

MEGA-11 v8 (RK-PUB, DMOE-5 / E1-R contract): ``router_logits(.., ctl=row)`` runs a second copy of the same patched
source (module ``m9_tc32_pub``) with one more epilogue mode, "pub": after each owner CTA's logits store (the "none"
store path, so the logits are bitwise those of the plain call), its 128 epilogue threads meet at a named barrier and one
thread does ``fence.acq_rel.gpu`` then ``st.relaxed.gpu ctl[4 + 4 b + q] = ctl[0]`` for the 8-row token blocks b and
64-expert quarters q its tile covers (v8c per-tile publish; no grid-wide count: v8a's global count + 32 st.release cost
+10.6..+12.7 us/call, v8b's count + 2 fences + 32 relaxed stores +1.4..+2.3). ``ctl`` is one row (int32 [144]) of
``pub.ctl()``; ``ctl[0]`` is the forward's step, bumped by pub.bump() at the model forward's start. M cap 256 (v8).
The plain path (``ctl=None``) is unchanged: same module, same source as m9v7 apart from the validation cap.
"""
import dataclasses
import importlib.util
import os
import sys
import tempfile

import torch

SRC = "sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue"
E_ALL, K_ALL, MAX_T = 256, 8192, 256  # v8: T 65-256 (B9-B32 verify rows) need M9_RK_MAX
_mod = None
_mod_pub = None

_PUB_HELPERS = """

#: MEGA-11 RK-PUB: named barrier of the publish epilogue (gate uses 7).
_PUB_BARRIER_ID = 9
#: ready[b][q] word index = _PUB_READY0 + 4 b + q (b = 8-row token block, q = 64-expert quarter)
_PUB_READY0 = 4


@dsl_user_op
def _pub_tile(ctl_ptr: cute.Pointer, off_bytes: Int32, nb: int, nq: int, *, loc=None, ip=None) -> None:
    \"\"\"This owner CTA's logits tile is stored (bar.sync'd): fence once, then release its ready[b][q] words (relaxed
    stores after the fence = a release pattern per word). nb = cta_n / 8 token blocks, nq = cta_m / 64 quarters.\"\"\"
    sts = "".join("st.relaxed.gpu.global.u32 [a+%d], s;\\n" % (4 * (4 * i + j)) for i in range(nb) for j in range(nq))
    llvm.inline_asm(
        None,
        [ctl_ptr.toint(loc=loc, ip=ip).ir_value(), off_bytes.ir_value()],
        "{\\n.reg .u64 a;\\n.reg .u64 d;\\n.reg .u32 s;\\n"
        "ld.relaxed.gpu.global.u32 s, [$0];\\n"
        "cvt.u64.u32 d, $1;\\n"
        "add.u64 a, $0, d;\\n"
        "fence.acq_rel.gpu;\\n" + sts + "}",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
"""

_PUB_TAIL = """


@cute.experimental.jit
def _bmm_pub(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    ctl: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(cute.recast_ptr(a.iterator, dtype=cutlass.TFloat32), cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(cute.recast_ptr(b.iterator, dtype=cutlass.TFloat32), cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        ctl,
        c,
        stream,
    )


def run_splitk_dense_pub(a, b, out, ctl, pdl: bool, tactic):
    \"\"\"``run_splitk_dense`` (no bias) plus the RK-PUB ready words in ``ctl`` (int32 [144], 16 B aligned).\"\"\"
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out))
    if ctl.dtype != _torch.int32 or ctl.dim() != 1 or ctl.shape[0] != 144 or not ctl.is_contiguous() or ctl.data_ptr() % 16:
        raise ValueError("pub ctl must be a contiguous, 16-byte aligned int32 [144] row")
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="pub",
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(ctl, 0), stream)
    return out
"""

_PUB_PATCHES = (
    ('_EPILOGUE_MODES = ("none", "silu", "gate")', '_EPILOGUE_MODES = ("none", "silu", "gate", "pub")'),
    ("""#: Rank that gathers partials and stores the output.
OWNER_RANK = 0
""", """#: Rank that gathers partials and stores the output.
OWNER_RANK = 0
""" + _PUB_HELPERS),
    ("""                rD.store(rAcc.load().to(c_dtype))
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
""", """                rD.store(rAcc.load().to(c_dtype))
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
            if cutlass.const_expr(self.epilogue_mode == "pub"):
                cute.arch.barrier(barrier_id=_PUB_BARRIER_ID, number_of_threads=self.epilog_threads)
                if epi_tid == 0:
                    _pub_tile(
                        mX.iterator,
                        Int32((_PUB_READY0 + 4 * (n_idx * (self.cta_n // 8)) + bidx * (self.cta_m // 64)) * 4),
                        self.cta_n // 8,
                        self.cta_m // 64,
                    )
"""),
    ("""    if epilogue_mode == "gate":
        return (
            *tensors,""", """    if epilogue_mode == "pub":
        return (*tensors, _from_dlpack_dynamic(_torch.zeros((144,), dtype=_torch.int32, device="cuda"), 0))
    if epilogue_mode == "gate":
        return (
            *tensors,"""),
    ("""    if epilogue_mode == "gate":
        compiled = cute_ext.compile(_bmm_gate, kernel, *compile_tensors, stream)""",
     """    if epilogue_mode == "pub":
        compiled = cute_ext.compile(_bmm_pub, kernel, *compile_tensors, stream)
    elif epilogue_mode == "gate":
        compiled = cute_ext.compile(_bmm_gate, kernel, *compile_tensors, stream)"""),
)


_BASE_PATCHES = (
    ("_AB_ELEMENT_BYTES = 2", "_AB_ELEMENT_BYTES = 4"),
    ("_MAX_M = 32", "_MAX_M = 256"),  # v8: 64 -> 256 (validation cap only; T <= 64 kernels unchanged)
    ("_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)",
     "_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16, _torch.float32)"),
    ("""    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,""", """    gemm_op(
        cute.make_tensor(cute.recast_ptr(a.iterator, dtype=cutlass.TFloat32), cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(cute.recast_ptr(b.iterator, dtype=cutlass.TFloat32), cute.select(b.layout, mode=[2, 1, 0])),
        c,"""),
)


def _build(name, patches, tail=""):
    s = open(importlib.util.find_spec(SRC).origin).read()
    for a, b in patches:
        if a not in s:
            raise RuntimeError(f"m9 rk_tc: vendored split-K source changed ({a[:40]!r} not found)")
        s = s.replace(a, b, 1)
    s += tail
    d = tempfile.mkdtemp(prefix=f"{name}_{os.getpid()}_")
    f = os.path.join(d, f"{name}.py")
    with open(f, "w") as fh:
        fh.write(s)  # the DSL compiler reads kernel source from disk
    sp = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _load():
    global _mod
    if _mod is None:
        _mod = _build("m9_tc32", _BASE_PATCHES)
    return _mod


def _load_pub():
    """The RK-PUB copy: the m9v7 patches, then the publish epilogue (a separate module; the plain path never sees it)."""
    global _mod_pub
    if _mod_pub is None:
        _mod_pub = _build("m9_tc32_pub", _BASE_PATCHES + _PUB_PATCHES, _PUB_TAIL)
    return _mod_pub


# T upper bound -> (mma_m, mma_n, split_k, ab_stages); best cold-L2 1-GPU tactics (bench5).
# Override with M9_TC_TACTICS="8:64,8,16,4;16:64,8,8,5;48:64,16,8,4;64:64,8,4,6" (e.g. fewer CTAs in-server, where the
# router shares SMs with the main stream's pre GEMM / all-gather / FP4 quant).
# v8 rows above T=64 (bench_rk 12-03 20:00, 1 GPU, 48 cold weight copies, us/call vs served cuBLAS TF32): T=96 (64,16,4,5)
# 5.76 vs 9.13, T=128 (64,16,4,5) 6.12 vs 9.26 (next (64,16,4,4) 6.41, (64,32,4,4) 7.07 at 64 CTAs), T=192 (64,32,4,4)
# 7.38 vs 9.57, T=256 (64,32,4,4) 7.72 vs 11.00. Only engaged when M9_RK_MAX > 64.
_DEFAULT = "8:64,8,16,4;16:64,8,8,5;48:64,16,8,4;64:64,8,4,6;128:64,16,4,5;256:64,32,4,4"


def _table():
    rows = []
    for item in os.environ.get("M9_TC_TACTICS", _DEFAULT).split(";"):
        hi, tac = item.split(":")
        rows.append((int(hi), tuple(int(v) for v in tac.split(","))))
    return sorted(rows)


def tactic_for(t, pub=False):
    m = _load_pub() if pub else _load()
    for hi, tac in _table():
        if t <= hi:
            return m.SplitKTactic(*tac)
    raise ValueError(f"m9 rk_tc: no tactic for T={t}")


def covered(x, w):
    return (
        x.is_cuda and x.dtype == torch.float32 and w.dtype == torch.float32 and x.dim() == 2 and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_T and x.shape[1] == K_ALL and tuple(w.shape) == (E_ALL, K_ALL)
        and x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 32 == 0
        and w.is_contiguous() and w.data_ptr() % 32 == 0 and x.device == w.device
    )


def router_logits(x, w, out=None, ctl=None):
    """``ctl`` (RK-PUB): one int32 [144] row of ``pub.ctl()``; the same logits plus its ready words."""
    t = x.shape[0]
    if out is None:
        out = torch.empty(t, E_ALL, dtype=torch.float32, device=x.device)
    if ctl is None:
        _load().run_splitk_dense(x, w.t(), None, out, pdl=True, tactic=tactic_for(t))
    else:
        _load_pub().run_splitk_dense_pub(x, w.t(), out, ctl, pdl=True, tactic=tactic_for(t, pub=True))
    return out
