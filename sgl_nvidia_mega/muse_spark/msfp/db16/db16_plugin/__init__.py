"""v0.2 (FXT-5): DB16_BIG env (default 256 = v0.1 behaviour) extends the presets' top row past M 256.
DB16-1 SGLang general plugin (SGLang 1119): TP8 D post-FFN all_gather_norm_residual launch config at M >= 96
(verify rows of B12-B32, 8 rows per request).

The served AG-norm (sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual) asks the module global
norm_residual_launch_config(hidden, M) for (cluster C, threads, prefetch). At M >= 65 it is the C = 1 persistent row
kernel (grid = min(M, num_sms); 256 threads + weight prefetch below M 192, 512 threads above). At M 192-256 every CTA
owns two rows. This plugin wraps that module global (AROUND) and, when DB16_AG names a preset, returns a different
(C, threads, prefetch) for the listed M. Presets 1-5 keep C = 1, so the grid stays min(M, num_sms) (computed in C++)
and the Lamport push / poll keeps the served co-residency (one CTA per SM, the multimem push pattern is unchanged):
only thread count and weight prefetch move. Preset 6 switches M 96-144 to the served small-M cluster kernel. Read at call time (mab twins A/B it in one server). The JIT module for a new config compiles
on the first eager call (capture_one's warmups).

  DB16_AG=0 / unset   served config. Every preset covers M 96-256 only (A0-A2 measured B16 / B24 / B32 = M 128 / 192
                      / 256 on TEP8); M > 256 and M < 96 keep the served config.
  DB16_AG=1           M 96-191: 512 threads + prefetch; M >= 192: 1024 threads, no prefetch
  DB16_AG=2           M 96-191: 1024 threads + prefetch; M >= 192: 1024 threads + prefetch
  DB16_AG=3           M 96-191: 512 threads, no prefetch; M >= 192: 512 threads + prefetch
  DB16_AG=4           M 96-191: 512 threads + prefetch; M >= 192: 512 threads + prefetch (A1 per-bin best: D / E)
  DB16_AG=5           M 96-191: 512 threads + prefetch; M >= 192: 1024 threads + prefetch
  DB16_AG=6           M 96-144: cluster kernel C = 2 (256 threads + prefetch, grid 2M <= 288); M 145-191:
                      512 + prefetch; M >= 192: 1024 + prefetch (= preset 5 outside M 96-144). Co-residency: the
                      C = 2 build takes 100 regs x 256 threads and 1.2 KB smem, so 2 CTAs / SM fit (cuobjdump
                      -res-usage on the 1119 JIT build) and a grid <= 2 x num_sms stays resident; the guard
                      refuses C > 1 when M x C > 2 x num_sms. Its arithmetic is the served M <= 64 cluster path.

Numerics (Q2): thread count changes the CTA tree order of the two FP32 sum-of-squares reductions; every element op is
the same. Prefetch only changes load timing (Q1).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("db16_plugin")
_HID = 8192
_BIG = int(__import__("os").environ.get("DB16_BIG", "256"))  # v0.2 (FXT-5 12-04, T512 rung 1): top of the preset range;
# default 256 = v0.1 (B32 x 8 verify rows); DB16_BIG=512 extends the M >= 192 row to the B33-64 verify rows (T 264-512)
# (read at import; prefill chunks > _BIG stay served)
# preset -> ((lo, hi, cluster, threads, prefetch), ...)
_PRESETS = {
    "1": ((96, 191, 1, 512, True), (192, _BIG, 1, 1024, False)),
    "2": ((96, 191, 1, 1024, True), (192, _BIG, 1, 1024, True)),
    "3": ((96, 191, 1, 512, False), (192, _BIG, 1, 512, True)),
    "4": ((96, 191, 1, 512, True), (192, _BIG, 1, 512, True)),
    "5": ((96, 191, 1, 512, True), (192, _BIG, 1, 1024, True)),
    "6": ((96, 144, 2, 256, True), (145, 191, 1, 512, True), (192, _BIG, 1, 1024, True)),
}
_NUM_SMS = None


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        import torch

        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_SMS


_LOGGED = set()


def _ag_cfg_around(original, hidden_size, num_tokens):
    cfg = original(hidden_size=hidden_size, num_tokens=num_tokens)
    p = os.environ.get("DB16_AG", "0")
    rows = _PRESETS.get(p)
    if not rows or hidden_size != _HID or cfg[0] != 1:
        return cfg
    for lo, hi, c, thr, pf in rows:
        if lo <= num_tokens <= hi and hidden_size % (c * thr * 8) == 0:
            if c > 1 and num_tokens * c > 2 * _num_sms():
                continue
            new = (c, thr, pf)
            if (p, num_tokens) not in _LOGGED:
                _LOGGED.add((p, num_tokens))
                logger.warning("db16: AG-norm M %d preset %s: %s -> %s", num_tokens, p, cfg, new)
            return new
    return cfg


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if os.environ.get("DB16_PLG", "0") in ("", "0"):
        logger.warning("db16 plugin loaded: nothing (DB16_PLG unset)")
        return
    HookRegistry.register(
        "sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual.norm_residual_launch_config",
        _ag_cfg_around, HookType.AROUND)
    logger.warning("db16 plugin v0.2 loaded: AG-norm launch config hook (DB16_AG=%s at load, M <= %d)", os.environ.get("DB16_AG", "0"), _BIG)
