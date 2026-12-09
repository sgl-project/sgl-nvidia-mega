"""MINTAIL-4: cuBLASLt BF16 x BF16 -> FP32 GEMM with a fixed algorithm configuration, for the Muse LM head
(MuseSpark1xLogitsProcessor: torch.mm(h.bf16, W.T, out_dtype=fp32)). ctypes over the libcublasLt torch loaded
(same plumbing as sgl_nvidia_mega muse_spark/components/gemm_lt.py, with an FP32 C/D layout).
out[m, n] = x[m, k] @ w[n, k]^T  <=>  column-major D[n, m] = op_T(A[k, n]) x B[k, m]. Fp32 compute and scale.
cfg = (ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID,
CLUSTER_SHAPE_ID). run(x, w, out, cfg, ws) is capturable (no allocation, one cublasLtMatmul on the current stream).
"""
import ctypes
import threading

import torch

LIB = "libcublasLt.so.13"
_COMPUTE_32F, _R_32F, _R_16BF = 68, 0, 14
_DESC_TRANSA, _DESC_TRANSB = 3, 4
_OP_N, _OP_T = 0, 1
_PREF_MAX_WS = 1
_CFG_U16 = (7, 8)
_lock = threading.Lock()
_st = {"lib": None, "dev": {}}
_ONE, _ZERO = ctypes.c_float(1.0), ctypes.c_float(0.0)


class Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class Heur(ctypes.Structure):
    _fields_ = [("algo", Algo), ("ws", ctypes.c_size_t), ("state", ctypes.c_int), ("waves", ctypes.c_float),
                ("res", ctypes.c_int * 4)]


def lib():
    if _st["lib"] is None:
        _st["lib"] = ctypes.CDLL(LIB)
    return _st["lib"]


def _ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: cuBLASLt status {rc}")


def _layout(dtype, rows, cols, ld):
    lay = ctypes.c_void_p()
    _ck(lib().cublasLtMatrixLayoutCreate(ctypes.byref(lay), ctypes.c_int(dtype), ctypes.c_uint64(rows),
                                         ctypes.c_uint64(cols), ctypes.c_int64(ld)), "layout")
    return lay


def dev_state(idx):
    st = _st["dev"].get(idx)
    if st is not None:
        return st
    with _lock:
        st = _st["dev"].get(idx)
        if st is None:
            lt = lib()
            h, d = ctypes.c_void_p(), ctypes.c_void_p()
            _ck(lt.cublasLtCreate(ctypes.byref(h)), "create")
            _ck(lt.cublasLtMatmulDescCreate(ctypes.byref(d), ctypes.c_int(_COMPUTE_32F), ctypes.c_int(_R_32F)), "desc")
            ta, tb = ctypes.c_int(_OP_T), ctypes.c_int(_OP_N)
            _ck(lt.cublasLtMatmulDescSetAttribute(d, ctypes.c_int(_DESC_TRANSA), ctypes.byref(ta), ctypes.c_size_t(4)), "ta")
            _ck(lt.cublasLtMatmulDescSetAttribute(d, ctypes.c_int(_DESC_TRANSB), ctypes.byref(tb), ctypes.c_size_t(4)), "tb")
            st = _st["dev"][idx] = {"h": h, "desc": d, "lay": {}, "algo": {}}
    return st


def layouts(st, m, n, k):
    key = (m, n, k)
    if key not in st["lay"]:
        st["lay"][key] = (_layout(_R_16BF, k, n, k), _layout(_R_16BF, k, m, k), _layout(_R_32F, n, m, n))
    return st["lay"][key]


def build(st, cfg):
    cfg = tuple(cfg)
    a = st["algo"].get(cfg)
    if a is not None:
        return a
    lt = lib()
    a = Algo()
    _ck(lt.cublasLtMatmulAlgoInit(st["h"], ctypes.c_int(_COMPUTE_32F), ctypes.c_int(_R_32F), ctypes.c_int(_R_16BF),
                                  ctypes.c_int(_R_16BF), ctypes.c_int(_R_32F), ctypes.c_int(_R_32F),
                                  ctypes.c_int(cfg[0]), ctypes.byref(a)), "algo init")
    for attr, val in zip(range(1, 9), cfg[1:]):
        v = ctypes.c_uint16(val) if attr in _CFG_U16 else ctypes.c_uint32(val)
        _ck(lt.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(a), ctypes.c_int(attr), ctypes.byref(v),
                                                    ctypes.c_size_t(ctypes.sizeof(v))), f"attr {attr}")
    st["algo"][cfg] = a
    return a


def algo_cfg(a):
    out = []
    for attr in range(0, 9):
        v = ctypes.c_uint16(0) if attr in _CFG_U16 else ctypes.c_uint32(0)
        n = ctypes.c_size_t(0)
        rc = lib().cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(a), ctypes.c_int(attr), ctypes.byref(v),
                                                        ctypes.c_size_t(ctypes.sizeof(v)), ctypes.byref(n))
        out.append(int(v.value) if rc == 0 else -1)
    return tuple(out)


def check(st, m, n, k, cfg):
    """(ok, workspace bytes) from cublasLtMatmulAlgoCheck."""
    A, B, C = layouts(st, m, n, k)
    try:
        a = build(st, cfg)
    except RuntimeError:
        return False, 0
    res = Heur()
    rc = lib().cublasLtMatmulAlgoCheck(st["h"], st["desc"], A, B, C, C, ctypes.byref(a), ctypes.byref(res))
    return rc == 0 and res.state == 0, int(res.ws)


def heuristics(st, m, n, k, ws_bytes, count=64):
    lt = lib()
    A, B, C = layouts(st, m, n, k)
    pref = ctypes.c_void_p()
    _ck(lt.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "pref")
    w = ctypes.c_uint64(ws_bytes)
    _ck(lt.cublasLtMatmulPreferenceSetAttribute(pref, ctypes.c_int(_PREF_MAX_WS), ctypes.byref(w), ctypes.c_size_t(8)),
        "pref ws")
    res = (Heur * count)()
    got = ctypes.c_int(0)
    _ck(lt.cublasLtMatmulAlgoGetHeuristic(st["h"], st["desc"], A, B, C, C, pref, ctypes.c_int(count), res,
                                          ctypes.byref(got)), "heuristic")
    return [(algo_cfg(res[i].algo), int(res[i].ws), float(res[i].waves)) for i in range(got.value)
            if res[i].state == 0]


def run(x, w, out, cfg, ws=None):
    m, k = x.shape
    n = w.shape[0]
    st = dev_state(x.device.index)
    A, B, C = layouts(st, m, n, k)
    a = build(st, cfg)
    wsp, wsn = (ctypes.c_void_p(ws.data_ptr()), ws.numel() * ws.element_size()) if ws is not None else (None, 0)
    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    _ck(lib().cublasLtMatmul(st["h"], st["desc"], ctypes.byref(_ONE), ctypes.c_void_p(w.data_ptr()), A,
                             ctypes.c_void_p(x.data_ptr()), B, ctypes.byref(_ZERO), ctypes.c_void_p(out.data_ptr()), C,
                             ctypes.c_void_p(out.data_ptr()), C, ctypes.byref(a), wsp, ctypes.c_size_t(wsn), stream),
        "matmul")
    return out
