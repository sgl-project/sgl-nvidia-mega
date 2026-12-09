"""DATTN-9 (a): TRT-LLM t48 swa_cl8q (one-wave fused SWA verify block) on SGLang's served layout. Upstream adoption:
TRT's CUDA source is vendored unmodified (trt_swa_cl8q.cu); GLUE below is the only change, applied at build time and
each edit asserted to match exactly once.

What the launch replaces (per SWA layer, target verify, q_len 8): FusedQKNorm (q/k RMS norm + RoPE + FP8 Q + FP8 K/V
store) -> trtllm-gen FMHA (window 2047) -> FusedRMSNormGate (weightless RMS norm x sigmoid(gate)). One launch per layer:
grid (4, HKV, requests), 4-CTA clusters, 1 CTA/SM; one wave up to 18 requests on 148 SMs.

GLUE (layout only; the arithmetic is TRT's except G5):
  G1 page ids: TRT bt[req][kv][page32] -> SGLang page table [req][page64]: page32 p -> 2 * pt[p >> 1] + (p & 1)
     (a virtual 32-key page id; K and V share it).
  G2 cached K/V loads: TRT pool [page32][HKV][32][64] -> SGLang NHD k_buffer / v_buffer [token][HKV][64]:
     token = page32_id * 32 + key; address ((token * HKV + h) * 64 + chunk * 16); V from v_buffer.
  G3 the step's K/V append: TRT bt page ids -> SGLang cache_loc[req * M + t] (the served out_cache_loc / swa loc);
     slot 0 (CUDA-graph padding) is never written, like the Triton qk_norm (the row is still staged for attention).
  G4 signature: + vpool (v_buffer), + cache_loc (int64), positions int64 (TRT's own CL8_POS64 variant).
  G5 (SGL_EPI=1, default) the norm-gate rounding point: TRT rounds bf16(a*inv) and bf16(sigmoid(g)) before the
     product; SGLang's served JIT norm_gate (norm_gate.cuh) keeps both fp32 and rounds once, with sigmoid =
     rcp.approx.ftz(1 + ex2.approx.ftz(-g * log2e)). SGL_EPI=1 takes SGLang's rounding point and sigmoid; SGL_EPI=0 is
     TRT's original epilogue (numerics arm only).
  Columns (no code change; kernel args): SGLang qkv = [q 1024 | k 128 | v 128 | gate 1024] per TP8 rank:
     q_stride 64, k_col0 1024, v_col0 1152, gate = qkv + 1280 (token stride = qkv row stride, head stride 64).
  The o_norm is weightless in the served model (MuseSpark1xRMSNorm(has_weight=False)), so no weight load is needed.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os

HKV_DEFAULT = 2
M_TOK = 8
_HERE = os.path.dirname(os.path.abspath(__file__))
SRC_FILE = os.path.join(_HERE, "trt_swa_cl8q.cu")
EX2, DIV = "ex2.approx.ftz.f32", "div.full.f32"  # TRT's CL8_EXACT_EX2 / CL8_EXACT_DIV
SMEM = {(1, 0): 192768, (1, 1): 229632, (0, 0): 172288, (0, 1): 209152}  # (PAR, KF16) -> dynamic smem bytes
NT = {1: 512, 0: 256}

GLUE = [
    # G4 signature
    ("int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {",
     "int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf,\n"
     "         u8* __restrict__ vpool, const long long* __restrict__ cache_loc) {"),
    # G1 page ids of the window's cached pages (before the wait)
    ("pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;",
     "pids[i] = (page * PG < past) ? SGL_PID(btr, page) : -1; (void)kv;"),
    # G2 cached K/V chunk loads: NHD split buffers
    ("v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));",
     "v = LDP(reinterpret_cast<const uint4*>((pl >= PAGES ? vpool : pool) + "
     "(((long long)pids[i] * PG + (w >> 2)) * HKV + h) * D + (w & 3) * 16));"),
    # G3a the step's rows: pool slot from cache_loc (K and V share it)
    ("pid = LDP(btr + kv * bt_kv_stride + page);",
     "pid = (int)LDP(cache_loc + (long long)req * M + t);"),
    # G3b append store: [token][HKV][64], never slot 0
    ("u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j;\n"
     "      *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);",
     "if (pid != 0) {\n"
     "        u8* dst = (kvsel ? vpool : pool) + ((long long)pid * HKV + h) * D + qt * 16 + 8 * j;\n"
     "        *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);\n"
     "      }"),
    # G5 norm-gate rounding point (SGL_EPI)
    ("const float sg0 = bf16r(1.f / (1.f + __expf(-gv[k][0]))), sg1 = bf16r(1.f / (1.f + __expf(-gv[k][1])));",
     "#if SGL_EPI\n"
     "      const float sg0 = sgl_sigmoid(gv[k][0]), sg1 = sgl_sigmoid(gv[k][1]);\n"
     "#else\n"
     "      const float sg0 = bf16r(1.f / (1.f + __expf(-gv[k][0]))), sg1 = bf16r(1.f / (1.f + __expf(-gv[k][1])));\n"
     "#endif"),
    ("const float r0 = bf16r(a0 * inv) * sg0;\n      const float r1 = bf16r(a1 * inv) * sg1;",
     "#if SGL_EPI\n"
     "      const float r0 = (a0 * inv) * sg0;\n      const float r1 = (a1 * inv) * sg1;\n"
     "#else\n"
     "      const float r0 = bf16r(a0 * inv) * sg0;\n      const float r1 = bf16r(a1 * inv) * sg1;\n"
     "#endif"),
]
PRELUDE = r"""
#ifndef SGL_EPI
#define SGL_EPI 1
#endif
#define SGL_PID(b, p) ((LDP((b) + ((p) >> 1)) << 1) | ((p) & 1))
// SGLang activation::sigmoid<kFastMath = true> (sgl_kernel/activation.cuh)
__device__ __forceinline__ float sgl_sigmoid(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return r;
}
"""


def glued_source(kf16=0):
    src = open(SRC_FILE).read()
    for a, b in GLUE:
        n = src.count(a)
        assert n == 1, f"glue anchor matched {n}x: {a[:80]!r}"
        src = src.replace(a, b)
    # PRELUDE goes after the header's helper definitions (LDP is defined there), before the CL8F helpers
    anchor = "// ======== swa_cl8f (cl8_tep8_fast)"
    assert src.count(anchor) == 1
    src = src.replace(anchor, PRELUDE + anchor)
    if not kf16:
        src = "#define KF16 0\n#define QE4 0\n" + src
    return src


def _chk(r):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"cuda error {err}")
    if isinstance(r, tuple):
        return r[1] if len(r) == 2 else r[1:]
    return None


class CL8Q:
    """One compiled variant. launch() is CUDA-graph capturable (cuLaunchKernelEx on the current torch stream)."""

    def __init__(self, hkv=HKV_DEFAULT, par=1, kf16=0, post=1, sgl_epi=1, arch=None):
        try:
            from cuda.bindings import driver as cu, nvrtc
        except ImportError:  # older cuda-python
            from cuda import cuda as cu, nvrtc
        import torch

        self.cu, self.hkv, self.par = cu, hkv, par
        self.smem, self.nt = SMEM[(par, kf16)], NT[par]
        src = glued_source(kf16)
        self.src_md5 = hashlib.md5(src.encode()).hexdigest()[:8]
        if arch is None:
            maj, mnr = torch.cuda.get_device_capability()
            arch = f"{maj}{mnr}"
        opts = [f"--gpu-architecture=sm_{arch}", "-std=c++17", "-default-device", f"-DHKV={hkv}", f"-DPAR={par}",
                "-DRS=1", "-DEARLYDEP=0", f"-DPOSTSTAGE={post}", "-DCL8_EXACT", "-DCL8_POS64",
                f'-DTRITON_EX2="{EX2}"', f'-DTRITON_DIV="{DIV}"', f"-DSGL_EPI={sgl_epi}"]
        self.opts = opts
        prog = _chk(nvrtc.nvrtcCreateProgram(src.encode(), b"dcl8q.cu", 0, [], []))
        bo = [o.encode() for o in opts]
        r = nvrtc.nvrtcCompileProgram(prog, len(bo), bo)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            lg = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, lg)
            raise RuntimeError(lg.decode(errors="replace")[-3000:])
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        cub = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, cub))
        self.cubin_md5 = hashlib.md5(cub).hexdigest()[:8]
        self.mod = _chk(cu.cuModuleLoadData(cub))
        self.fn = _chk(cu.cuModuleGetFunction(self.mod, b"swa_cl8q"))
        _chk(cu.cuFuncSetAttribute(self.fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                   self.smem))
        A = cu.CUfunction_attribute
        self.regs = int(_chk(cu.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)))
        self.lmem = int(_chk(cu.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn)))
        self._dummy = torch.zeros(16, dtype=torch.int64, device="cuda")
        self._one = {}

    def kv_scale_one(self, device):
        import torch

        t = self._one.get(str(device))
        if t is None:
            t = self._one[str(device)] = torch.ones(1, dtype=torch.float32, device=device)
        return t

    def launch(self, qkv, k_buf, v_buf, page_table, seq_lens, cos_sin, positions, cache_loc, out, *, reqs,
               num_q_heads, sm_scale, prep_eps, gate_eps, gate_col0=None, k_col0=None, v_col0=None, rope=1, pdl=True,
               stream=None):
        """qkv [reqs*8, W] bf16 row-major (SGLang [q | k | v | gate]); k_buf / v_buf FP8 [tokens, HKV*64] (NHD);
        page_table int32 [>= reqs, pages64]; seq_lens int32 [reqs] (incl. the 8 verify tokens); cos_sin f32 [pos, 64];
        positions int64 [reqs*8]; cache_loc int64 [reqs*8]; out bf16 [reqs*8, Hq*64]. sm_scale = the layer's bmm1
        (q_scale = k_scale = v_scale = 1)."""
        import torch

        cu = self.cu
        d = 64
        hq = num_q_heads
        qs = hq * d
        kc0 = qs if k_col0 is None else k_col0
        vc0 = qs + self.hkv * d if v_col0 is None else v_col0
        gc0 = qs + 2 * self.hkv * d if gate_col0 is None else gate_col0
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 4, self.hkv, reqs
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.nt, 1, 1
        cfg.sharedMemBytes = self.smem
        cfg.hStream = cu.CUstream(stream if stream is not None else torch.cuda.current_stream().cuda_stream)
        a1 = cu.CUlaunchAttribute()
        a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = 4, 1, 1
        attrs = [a1]
        if pdl:
            a2 = cu.CUlaunchAttribute()
            a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a2.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a2)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        vp, ll, fl, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_float, ctypes.c_int
        es = qkv.element_size()
        vals = (qkv.data_ptr(), qkv.stride(0), k_buf.data_ptr(), page_table.data_ptr(), page_table.stride(0), 0,
                seq_lens.data_ptr(), self.kv_scale_one(qkv.device).data_ptr(), cos_sin.data_ptr(),
                positions.data_ptr(), float(prep_eps), 1.0, float(sm_scale) * math.log2(math.e), out.data_ptr(),
                out.stride(0), qkv.data_ptr() + gc0 * es, qkv.stride(0), d, float(gate_eps), M_TOK, d, kc0, vc0,
                int(rope), int(bool(pdl)), self._dummy.data_ptr(), v_buf.data_ptr(), cache_loc.data_ptr())
        types = (vp, ll, vp, vp, ll, ll, vp, vp, vp, vp, fl, fl, fl, vp, ll, vp, ll, ll, fl, ii, ii, ii, ii, ii, ii, vp,
                 vp, vp)
        _chk(cu.cuLaunchKernelEx(cfg, self.fn, (vals, types), 0))
