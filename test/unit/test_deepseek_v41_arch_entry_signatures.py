# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shared (architecture-agnostic) modules call each architecture directory's kernels
only with what that directory has. Where sm103 resolves (B300 / GB300, or no GPU), a
read of an sm107-only module or attribute, or an sm107-only keyword, must sit behind a
gate that keeps it off that path, and on Rubin (sm107) likewise for an sm103-only one.

Two parts:

* The inventory (no imports of the directories): every call into an ``arch.kernels`` /
  ``arch.kernel_module`` handle in a shared module, checked against both directories'
  sources. A literal keyword or eager module read that a directory lacks fails. An
  attribute read, or a ``**({...} if c else {})`` keyword, that one directory lacks
  passes only when GATED names its gate. GATED must stay exact: an entry no longer found
  fails too.
  Out of reach: methods of objects that kernels return (``slot.gemm``), which the
  shared modules probe with ``getattr`` / ``hasattr``.
* The call paths, on the directory this process resolves (sm103 on CPU, sm107 on
  Rubin), against autospecs of that directory's real entry points: the gates close where
  the directory lacks the kernel (no flag faked on), and swap-AB, the fused indexer
  consumer, hop A's runner and the boundaries' seam take the shared modules' calls.
  The runtime's SM107_ONLY_SLOTS are taken on Rubin only, and ``boundary.build`` runs
  on a default start and with the sm107-only hop A / seam slots listed, at attention
  TP4 (16 local heads) and TP8
  (8): off Rubin each asked-for slot declines with one log. hop_a.build and Boundaries
  also decline the two slots themselves when asked for them directly.
"""

import ast
import importlib
import importlib.util
import logging
import sys
import types
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import arch

PACKAGE = Path(arch.__file__).resolve().parent
PKG = "sgl_nvidia_mega.deepseek_v41"
ARCH_DIRS = ("sm103", "sm107")

# (shared module, function, what one directory lacks) -> the gate that keeps that
# directory off it.
# "module p": the directory has no kernel module p; "p.name": module p has no name;
# "p.f(**kw)": f has no parameter kw, passed in a conditional ``**{...}``.
_QNORM_DEFER = "ChainOps.qnorm_defer: qnorm_defer_applies (sm107)"
_STORES = "ChainOps.qkv_norm_store / kv_store: qkv_norm_store_applies / kv_store_applies (sm107)"
_WIDE = (
    "wide_tactic: None off sm107 (qkv_a_wide / wq_b_wide / wo_b_wide, Mxfp8Rows.wide)"
)
_SEAM = "Boundaries._seam: seam and sm107 only"
_WIDE_HEAD = "LowMLmHeadMethod.wide: logits.WIDE_DIRECTORIES (sm103)"
_K128 = "moe.gemm2_options: arch_takes('gemm2_k128_3cta') (SM103_ONLY_SLOTS)"
_DOWN_LL = "SharedLL: takes('shared_down_ll') (SM103_ONLY_SLOTS)"
_ATTNE = "attnE.Shadow: prepared only where slot attn_e built (attnE_applies: sm107)"
_SKIP_ROPE = "chain.core_lean_skips_rope (sm103); sm107 takes core_lean.identity_rope"
_COMPRESSOR_FAST = (
    "StepCompressor: built where slot attn_compressor_fast runs (SLOT_ARCHES: sm103)"
)
_LM_HEAD_BF16 = (
    "DraftLmHead.bf16_fused: takes('draft_lm_head_bf16') (SLOT_ARCHES: sm103)"
)
GATED = {
    ("attention/chain.py", "attnE_decode", "module attention.vllm_sparse_mla.sparse_mla_cute"): "AttentionStep.attnE: attnE_applies (sm107)",
    ("attention/attnE.py", "Shadow.__init__", "module attention.attnE_shadow"): _ATTNE,
    ("attention/attnE.py", "Shadow._convert", "module attention.attnE_shadow"): _ATTNE,
    ("attention/attnE.py", "Shadow._pack", "module attention.attnE_shadow"): _ATTNE,
    ("attention/attnE.py", "Shadow.inputs", "module attention.attnE_shadow"): _ATTNE,
    ("attention/chain.py", "qnorm_defer_tactics", "module attention.qnorm_defer"): _QNORM_DEFER,
    ("attention/chain.py", "qnorm_defer_workspace", "module attention.qnorm_defer"): _QNORM_DEFER,
    ("attention/chain.py", "ChainOps.__init__", "module attention.qnorm_defer"): _QNORM_DEFER,
    ("attention/chain.py", "ChainOps.qkv_a", "module attention.qnorm_defer"): _QNORM_DEFER,
    ("attention/chain.py", "ChainOps.compute_q_b", "module attention.qnorm_defer"): _QNORM_DEFER,
    ("attention/chain.py", "stores_window_early", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "qkv_norm_store_cache", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "kv_store_cache", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "_v4_window_cache", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "ChainOps.store_kv", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "ChainOps.norm_and_store", "module attention.qkv_norm_store"): _STORES,
    ("attention/chain.py", "wide_tactic", "mxfp8_ll.wide_tactic"): _WIDE,
    ("attention/chain.py", "qkv_a_wide", "mxfp8_ll.one_wave_wide"): _WIDE,
    ("attention/chain.py", "ChainOps.qkv_a", "mxfp8_ll.linear_wide"): _WIDE,
    ("attention/chain.py", "ChainOps.index_q_b", "mxfp8_ll.linear_wide"): _WIDE,
    ("attention/chain.py", "ChainOps.compute_q_b", "mxfp8_ll.linear_wide"): _WIDE,
    ("attention/chain.py", "wo_b", "mxfp8_ll.linear_wide"): _WIDE,
    ("attention/chain.py", "precompile", "mxfp8_ll.precompile_wide"): _WIDE,
    ("attention/indexer.py", "StepIndexer.query", "mxfp8_ll.linear_wide"): _WIDE,
    ("draft_attention.py", "precompile", "mxfp8_ll.precompile_wide"): _WIDE,
    ("attention/chain.py", "sparse_decode", "attention.swapab.swapab_attention(**swa_head_after_wait)"): "stores_window_early (sm107's stores)",
    ("attention/indexer.py", "StepIndexer._consume_fused", "attention.reindex_select.reindex_select(**trigger_after_wait)"): "arch.directory() == 'sm107'",
    ("attention/indexer.py", "StepIndexer._consume_fused", "attention.reindex_select.reindex_select(**query_after_wait)"): "Query.early: index_q_early needs reindex_select.READS_QUERY_AFTER_WAIT (sm107)",
    ("boundary/boundaries.py", "Boundaries.__init__", "module moe.persistent_pair"): _SEAM,
    ("boundary/boundaries.py", "Boundaries.post", "module moe.persistent_pair"): _SEAM,
    ("boundary/boundaries.py", "Boundaries._rearm_seam", "module moe.persistent_pair"): _SEAM,
    ("boundary/hop_a.py", "build", "runner.Runner.build_hop(**hop_a_start_trigger)"): "hop_a.build: off sm107, declined at entry",
    ("boundary/hop_a.py", "build", "runner.Runner.build_hop(**seam)"): "hop_a.build: off sm107, declined at entry",
    ("moe/routed.py", "build_layers", "moe.routed_expert_gemm.RoutedExpertGemm.bind_persistent"): "hasattr(gemm, 'bind_persistent')",
    ("moe/routed.py", "localize", "moe.routed_expert_gemm.localize_reason"): "getattr(gemms, 'localize_w13', None) (sm107)",
    # what sm107 lacks
    ("attention/chain.py", "precompile", "attention.wo_a.precompile(**skip_rope)"): _SKIP_ROPE,
    ("attention/chain.py", "wo_a", "attention.wo_a.fused_rope_wo_a(**skip_rope)"): _SKIP_ROPE,
    ("draft_attention.py", "precompile", "attention.wo_a.precompile(**skip_rope)"): _SKIP_ROPE,
    ("draft_attention.py", "_wo_a", "attention.wo_a.fused_rope_wo_a(**skip_rope)"): _SKIP_ROPE,
    ("attention/compressor.py", "StepCompressor.__init__", "module attention.fused_compress_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.__init__", "module attention.fused_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.check", "module attention.fused_compress_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.check", "module attention.fused_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.fused_compress_and_index_k", "module attention.fused_compress_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.fused_compress_and_index_k", "module attention.fused_index_k"): _COMPRESSOR_FAST,
    ("attention/compressor.py", "StepCompressor.fused_index_k", "module attention.fused_index_k"): _COMPRESSOR_FAST,
    ("sampler/__init__.py", "DraftLmHead.__init__", "module lm_head_bf16"): _LM_HEAD_BF16,
    ("sampler/__init__.py", "DraftLmHead.forward_with_norm", "module lm_head_bf16"): _LM_HEAD_BF16,
    ("sampler/__init__.py", "DraftLmHead.fuses_norm", "module lm_head_bf16"): _LM_HEAD_BF16,
    ("sampler/__init__.py", "DraftLmHead.tune", "module lm_head_bf16"): _LM_HEAD_BF16,
    ("logits/__init__.py", "LowMLmHeadMethod.apply", "lm_head_mxfp8.matmul_wide"): _WIDE_HEAD,
    ("logits/__init__.py", "build", "mxfp8_ll.lm_head_tuned"): "slot target_lm_head_ll: default_takes (SM107_ONLY_SLOTS)",
    ("logits/__init__.py", "LowMLmHeadMethod.tune", "lm_head_mxfp8.precompile_wide"): _WIDE_HEAD,
    ("moe/routed.py", "build_layers", "moe.routed_expert_gemm.RoutedExpertGemm(**gemm2_k128)"): _K128,
    ("moe/routed.py", "build_layers", "moe.routed_expert_gemm.gemm2_k128_applies"): _K128,
    ("moe/shared_ll.py", "SharedLL.__init__", "mxfp8_ll.pad_weight_k_128"): _DOWN_LL,
    ("moe/shared_ll.py", "SwigluFold.__init__", "mxfp8_ll.swiglu_mxfp8_buffers(**q_stride)"): _DOWN_LL,
}  # fmt: skip

# --- the inventory --------------------------------------------------------------------

Site = namedtuple("Site", "rel qual line kind path name kwargs splats")


def _arch_call(node):
    """(``kernels`` / ``kernel_module``, path) of ``arch.<that>("path")``, else None."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("kernels", "kernel_module")
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "arch"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        return node.func.attr, node.args[0].value
    return None


def _splat_keys(value):
    if isinstance(value, ast.Dict):
        return [k.value for k in value.keys if isinstance(k, ast.Constant)]
    if isinstance(value, ast.IfExp):
        return _splat_keys(value.body) + _splat_keys(value.orelse)
    return [f"<{ast.unparse(value)}>"]


class _Scan(ast.NodeVisitor):
    """Calls, attribute reads and eager module reads through arch handles, by the
    function they sit in. Handles bind per scope (``self.x`` on the class)."""

    def __init__(self, rel):
        self.rel, self.stack, self.kinds, self.sites = rel, [], [], []
        self.scopes = {"": {}}

    def _lookup(self, expr):
        key = ast.unparse(expr)
        for i in range(len(self.stack), -1, -1):
            hit = self.scopes.get(".".join(self.stack[:i]), {}).get(key)
            if hit:
                return hit
        return None

    def _resolve(self, expr):
        """("module", p) | ("member", p, dotted) | ("instance", p, cls) | None"""
        call = _arch_call(expr)
        if call:
            return ("module", call[1])
        if isinstance(expr, ast.Attribute):
            base = self._resolve(expr.value)
            if base and base[0] == "module":
                return ("member", base[1], expr.attr)
            if base and base[0] == "instance":
                return ("member", base[1], f"{base[2]}.{expr.attr}")
        return self._lookup(expr)

    def _scoped(self, node):
        self.stack.append(node.name)
        self.kinds.append(type(node))
        self.scopes.setdefault(".".join(self.stack), {})
        self.generic_visit(node)
        self.stack.pop()
        self.kinds.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def visit_Assign(self, node):
        self.generic_visit(node)
        if len(node.targets) != 1:
            return
        target, value, bound = node.targets[0], node.value, None
        if isinstance(value, ast.Call) and not _arch_call(value):
            r = self._resolve(value.func)
            if r and r[0] == "member":
                bound = ("instance", r[1], r[2])
        else:
            bound = self._resolve(value)
        if not bound:
            return
        depth = len(self.stack)
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and depth >= 2
            and self.kinds[-2] is ast.ClassDef
        ):
            depth -= 1  # self.x: every method of the class reads it
        self.scopes[".".join(self.stack[:depth])][ast.unparse(target)] = bound

    def _site(self, node, kind, path, name="", kwargs=(), splats=()):
        site = Site(
            self.rel,
            ".".join(self.stack),
            node.lineno,
            kind,
            path,
            name,
            kwargs,
            splats,
        )
        self.sites.append(site)  # fmt: skip

    def visit_Call(self, node):
        self.generic_visit(node)
        call = _arch_call(node)
        if call:
            if call[0] == "kernel_module":  # kernels() is lazy: its reads are the sites
                self._site(node, "module", call[1])
            return
        r = self._resolve(node.func)
        if r and r[0] == "member":
            kws = tuple(k.arg for k in node.keywords if k.arg)
            splats = tuple(
                s for k in node.keywords if k.arg is None for s in _splat_keys(k.value)
            )
            self._site(node, "call", r[1], r[2], kws, splats)

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            base = self._resolve(node.value)
            if base and base[0] == "module":
                self._site(node, "attr", base[1], node.attr)


def _sites(package=PACKAGE):
    sites = []
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(package)
        if rel.parts[0] in ARCH_DIRS:
            continue
        scan = _Scan(rel.as_posix())
        scan.visit(ast.parse(path.read_text()))
        sites += scan.sites
    return sites


def _module_tree(package, directory, path):
    base = package / directory / path.replace(".", "/")
    for f in (base.with_suffix(".py"), base / "__init__.py"):
        if f.exists():
            return ast.parse(f.read_text())
    return None


def _top(tree, name):
    """The top-level definition of ``name`` in a module's source (also under if/try)."""
    for n in tree.body:
        for x in ast.walk(n) if isinstance(n, (ast.If, ast.Try)) else (n,):
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if x.name == name:
                    return x
            elif isinstance(x, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == name for t in x.targets):
                    return x
            elif isinstance(x, ast.AnnAssign):
                if isinstance(x.target, ast.Name) and x.target.id == name:
                    return x
            elif isinstance(x, (ast.Import, ast.ImportFrom)):
                if any((a.asname or a.name.split(".")[0]) == name for a in x.names):
                    return x
    return None


def _parameters(package, directory, path, dotted):
    """(parameter names, takes **kwargs) of ``path``'s ``dotted`` (a function, a class's
    __init__ or a class's method) in ``directory``'s source; None where not a def."""
    tree = _module_tree(package, directory, path)
    head, *rest = dotted.split(".")
    node = _top(tree, head) if tree else None
    for part in rest:
        if not isinstance(node, ast.ClassDef):
            return None
        node = next((n for n in node.body if getattr(n, "name", None) == part), None)
    if isinstance(node, ast.ClassDef):
        node = next(
            (n for n in node.body if getattr(n, "name", None) == "__init__"), None
        )
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    a = node.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}, a.kwarg is not None


def _lacks(package, site, directory):
    """(literal, conditional): what ``site`` reads or passes that ``directory`` lacks."""
    tree = _module_tree(package, directory, site.path)
    if tree is None:
        return [], [f"module {site.path}"]
    if site.kind == "module":
        return [], []
    head, *rest = site.name.split(".")
    top = _top(tree, head)
    if top is None:
        return [], [f"{site.path}.{head}"]
    if site.kind == "attr" or (rest and not isinstance(top, ast.ClassDef)):
        return [], []  # rest: a method of what a kernel function returned
    found = _parameters(package, directory, site.path, site.name)
    if found is None:
        if rest:  # Class.method: the method itself
            return [], [f"{site.path}.{site.name}"]
        return [], []
    names, var_kw = found
    if var_kw:
        return [], []
    call = f"{site.path}.{site.name}"
    return (
        [f"{call}({k}=)" for k in site.kwargs if k not in names],
        [f"{call}(**{k})" for k in site.splats if k not in names],
    )


def _inventory(package=PACKAGE):
    """(literal misses, conditional misses by GATED key) over both directories."""
    literal, conditional = [], {}
    for site in _sites(package):
        for directory in ARCH_DIRS:
            hard, soft = _lacks(package, site, directory)
            literal += [f"{directory}: {site.rel}:{site.line} {m}" for m in hard]
            for miss in soft:
                key = (site.rel, site.qual, miss)
                conditional.setdefault(key, []).append(f"{directory}:{site.line}")
    return literal, conditional


def test_every_shared_call_fits_both_directories():
    literal, conditional = _inventory()
    assert not literal, "\n".join(["keywords a directory lacks:"] + literal)
    ungated = {k: v for k, v in conditional.items() if k not in GATED}
    assert not ungated, "\n".join(
        ["reads or keywords a directory lacks, with no gate in GATED:"]
        + [f"{k} at {v}" for k, v in sorted(ungated.items())]
    )
    stale = sorted(set(GATED) - set(conditional))
    assert not stale, f"GATED entries the shared modules no longer need: {stale}"
    # every gated read is one directory's: the other has all a shared module reads there
    assert all(
        len({loc.split(":")[0] for loc in locs}) == 1 for locs in conditional.values()
    ), conditional


# --- the call paths, on this process's directory -------------------------------------


def _has_module(path):
    try:
        return importlib.util.find_spec(f"{PKG}.{arch.directory()}.{path}") is not None
    except ModuleNotFoundError:  # its parent package is missing too
        return False


def _bf16():
    return SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))


def _attn(indexer=None):
    """A layer meeting every condition of the sm107 gates but the architecture."""
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    return SimpleNamespace(
        layer_id=3,
        indexer=indexer,
        fuse_wqa_wkv=True,
        q_lora_rank=1024,
        q_norm=_bf16(),
        kv_norm=_bf16(),
        compress_ratio=1,
        n_local_heads=chain.ATTNE_HEADS,
        _local_attn_sink=lambda heads: torch.zeros(heads),
    )


def test_the_sm107_gates_close_where_the_directory_lacks_the_kernel(monkeypatch):
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    assert chain.qnorm_defer_applies(_attn()) is _has_module("attention.qnorm_defer")
    store = _has_module("attention.qkv_norm_store")
    assert chain.qkv_norm_store_applies(_attn(indexer=object())) is store
    assert chain.kv_store_applies(_attn()) is store
    attne = _has_module("attention.vllm_sparse_mla.sparse_mla_cute")
    assert chain.attnE_applies(_attn()) is attne
    # the wide tile: a linear the low-latency GEMM takes (a layer condition)
    monkeypatch.setattr(chain, "_ll_linear_applies", lambda linear: True)
    linear = SimpleNamespace(weight=torch.zeros(1))
    mxfp8_ll = arch.kernel_module("mxfp8_ll")
    if not hasattr(mxfp8_ll, "wide_tactic"):
        assert chain.wide_tactic(linear, 16) is None
    else:
        wide = mock.create_autospec(mxfp8_ll.wide_tactic, return_value="tactic")
        monkeypatch.setattr(mxfp8_ll, "wide_tactic", wide)
        assert chain.wide_tactic(linear, 16) == "tactic"


def _store_flags():
    """The window-store flags ChainOps can set on this directory, at their widest."""
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    return SimpleNamespace(
        qkv_norm_store=chain.qkv_norm_store_applies(_attn(indexer=object())),
        kv_store=chain.kv_store_applies(_attn()),
    )


ROWS = (1, 2, 6, 8, 12, 16, 24, 48)


def test_the_window_stores_run_early_only_where_they_are_built():
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    flags = _store_flags()
    for rows in ROWS:
        early = chain.stores_window_early(flags, rows)
        if not (flags.qkv_norm_store or flags.kv_store):
            assert early is False


@pytest.mark.parametrize("kv_before_wait", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_swapab_takes_sparse_decodes_call(monkeypatch, kv_before_wait, rows):
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    swapab = arch.kernel_module("attention.swapab")
    attend = mock.create_autospec(swapab.swapab_attention)
    monkeypatch.setattr(swapab, "swapab_attention", attend)
    monkeypatch.setattr(chain, "resolve_caches", lambda attn, view, rows: (None,) * 6)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # as AttentionStep routes it: the head after the wait where the stores run early
    head = kv_before_wait and chain.stores_window_early(_store_flags(), rows)
    chain.sparse_decode(
        _attn(),
        None,
        torch.zeros(rows, 16, 512, dtype=torch.bfloat16),
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros(8, 64),
        kv_before_wait=kv_before_wait,
        swa_head_after_wait=head,
    )
    kw = attend.call_args.kwargs
    assert kw.get("swa_head_after_wait") is (True if head else None)
    assert kw["kv_before_wait"] is kv_before_wait


ROPE = "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope"


def _query_early(monkeypatch, indexer):
    """Whether the step releases the index query early (INDEX_Q_EARLY_TRIGGER) on this
    directory, as StepIndexer.index_q_early decides it with an SGLang whose pack takes
    ``early_trigger`` and the fused consumer on: the directory's contract decides. False
    on a tree without the pairing."""
    decide = getattr(indexer.StepIndexer, "index_q_early", None)
    if decide is None:
        return False
    rope = types.ModuleType(ROPE)

    def pack(q, freqs, positions, head_weights, scale, *, early_trigger=False):
        raise AssertionError("not called")

    rope.index_q_rope_pack_weights = pack
    monkeypatch.setitem(sys.modules, ROPE, rope)
    return decide(SimpleNamespace(_q_early=None, fused=True))


@pytest.mark.parametrize("released", [False, True])
def test_the_fused_indexer_consumer_takes_its_call(monkeypatch, released):
    """reindex_select's call fits this directory's: TOPK_SMALL_EARLY_TRIGGER's
    trigger_after_wait on sm107 only, and query_after_wait only where the step released
    the query early, which only a directory whose consumer reads it after its wait
    (READS_QUERY_AFTER_WAIT, sm107) allows."""
    from sgl_nvidia_mega.deepseek_v41.attention import indexer

    reindex = arch.kernel_module("attention.reindex_select")
    early = released and _query_early(monkeypatch, indexer)
    reads_after = getattr(reindex, "READS_QUERY_AFTER_WAIT", False)
    assert not early or reads_after
    select = mock.create_autospec(reindex.reindex_select)
    monkeypatch.setattr(reindex, "reindex_select", select)
    monkeypatch.setattr(torch.cuda, "current_stream", mock.MagicMock())
    rows, heads = 4, 64
    data = SimpleNamespace(
        q_fp4=torch.zeros(rows, 1, heads, 32, dtype=torch.uint8),
        q_sf=torch.zeros(rows, 1, heads),
        weights=torch.zeros(rows, heads),
        weights_bf16=None,
        early=early,
    )
    table = SimpleNamespace(
        ready=None,
        phys_blocks=torch.zeros(rows, 8, dtype=torch.int32),
        valid_lens=torch.zeros(rows, dtype=torch.int32),
    )
    out = torch.zeros(rows, 512, dtype=torch.int32)
    indexer.StepIndexer._consume_fused(data, torch.zeros(1), table, out)
    kw = select.call_args.kwargs
    assert kw.get("trigger_after_wait") is (
        True if arch.directory() == "sm107" else None
    )
    assert kw.get("query_after_wait") is (True if early else None)
    if arch.directory() != "sm107":
        assert "query_after_wait" not in kw


# The slot forms a start can take: none listed (a default start), or a list replacing
# the defaults
FORMS = ("default", "listed")
# the sm107-only hop A / seam slots, with what they need listed beside them
SM107_SLOTS = ("hop_a_start_trigger", "moe_seam")
NEEDED = ("hop_a", "hop_b", "moe", "moe_persistent")


def _start(monkeypatch, runtime, form, extra):
    """Set ``SLOTS_ENV`` and ``runtime.SLOTS`` for ``form`` with ``extra`` slots."""
    if form == "default":
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    else:
        monkeypatch.setenv(runtime.SLOTS_ENV, ",".join(sorted(set(extra))))
    monkeypatch.setattr(runtime, "SLOTS", runtime._requested_slots())
    if hasattr(runtime, "_ARCH_DECLINED"):  # its decline logs: once per process
        monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())


def _requested(runtime, slot, heads, padded=None):
    """Whether the start asks for ``slot`` at ``heads`` local heads, whatever the GPU:
    in SLOTS and, on a default start, at attention TP8 only for TP8_DEFAULT_SLOTS and
    RUBIN_ATTN_TP8_SLOTS, and engram_tail only with engram_split_wkv (``padded``, the
    routed experts' padded width, keys nothing)."""
    if slot not in runtime.SLOTS:
        return False
    tp8 = runtime.TP8_DEFAULT_SLOTS | getattr(
        runtime, "RUBIN_ATTN_TP8_SLOTS", frozenset()
    )
    if runtime.default_start():
        if slot in tp8:
            return heads == runtime.TP8_LOCAL_HEADS
        if slot == "engram_tail":
            return _requested(runtime, "engram_split_wkv", heads)
    return True


def _default_takes(runtime, slot, heads, padded):
    """``runtime.default_takes`` at this shape (the heads alone key it)."""
    return runtime.default_takes(slot, heads)


def _declines(caplog, slot):
    """The decline logs of ``slot`` (the runtime's "declined", the builds' "declines")."""
    return sum(f"slot {slot} declin" in r.getMessage() for r in caplog.records)


# (local heads, routed experts' padded width): attention TP4 at MoE TP4 (the TP4 decode
# shape), attention TP4 without that MoE shape, attention TP8 at MoE TP8
SHAPES = [(16, 640), (16, None), (8, 384)]


@pytest.mark.parametrize("heads, padded", SHAPES)
@pytest.mark.parametrize("form", FORMS)
def test_the_sm107_only_slots_are_taken_on_rubin_only(
    monkeypatch, caplog, form, heads, padded
):
    from sgl_nvidia_mega.deepseek_v41 import runtime

    only = sorted(getattr(runtime, "SM107_ONLY_SLOTS", SM107_SLOTS))
    _start(monkeypatch, runtime, form, only)
    caplog.set_level(logging.INFO)
    sm107 = arch.directory() == "sm107"
    for slot in only:
        asked = _requested(runtime, slot, heads, padded)
        for _ in range(2):  # asked twice, logged once
            took = (
                _default_takes(runtime, slot, heads, padded)
                if hasattr(runtime, "default_takes")
                else runtime.takes(slot)
            )
            assert took is (sm107 and asked), slot
        if not sm107:
            assert _declines(caplog, slot) == int(asked)
    if sm107:
        assert not any("declin" in r.getMessage() for r in caplog.records)


def _model(heads, padded=None):
    """Stand-in layers at ``heads`` local heads; with ``padded``, routed experts whose
    MXFP4 w2 (two values a byte) has that padded intermediate width."""
    wo_b_split = arch.kernel_module("attention.wo_b_split")
    # TP8's wo_b fits the default split; TP4's has twice its inputs
    k = wo_b_split.DEFAULT_MAX_INPUTS * (1 if heads == 8 else 2)
    wo_b = SimpleNamespace(weight=torch.empty(7168, k, device="meta"))
    mlp = None
    if padded is not None:
        w2 = torch.empty(384, 7168, padded // 2, dtype=torch.uint8, device="meta")
        mlp = SimpleNamespace(experts=SimpleNamespace(w2_weight=w2))

    def layer(i):
        attn = SimpleNamespace(
            layer_id=i,
            n_local_heads=heads,
            wo_b=wo_b,
            accepts_mxfp8_swizzled_input=lambda: False,
        )
        return SimpleNamespace(
            layer_id=i, self_attn=attn, mlp=mlp, boundary_mhc_fusions=False, engram=None
        )

    m = SimpleNamespace(layers=[layer(0), layer(1)], start_layer=0, end_layer=2)
    cfg = SimpleNamespace(hidden_size=7168, hc_mult=4, num_experts_per_tok=6)
    return SimpleNamespace(model=m, config=cfg)


CTX = SimpleNamespace(widths=(1, 2, 4, 8), deadline_s=10.0, tokens_per_request=1)
GROUP = SimpleNamespace(
    rank_in_group=0, world_size=1, device_group=None, cpu_group=None
)


@pytest.fixture
def hop(monkeypatch, caplog):
    """Autospecs of this directory's hop A runner, split publisher and two-shot hops (the
    runner instance returned); one rank's gather; INFO logs captured."""
    from sgl_nvidia_mega.deepseek_v41.boundary import prenorm

    runner = arch.kernel_module("runner")
    Runner = mock.create_autospec(runner.Runner)
    instance = Runner.return_value
    instance.precompile_publish.return_value = [1, 2, 4, 8]
    instance.hop = object()
    Split = mock.create_autospec(runner.SplitPublisher)
    Split.return_value.add.return_value = ""
    Split.return_value.bytes.return_value = 0
    monkeypatch.setattr(runner, "Runner", Runner)
    monkeypatch.setattr(runner, "SplitPublisher", Split)
    two_shot = arch.kernel_module("two_shot_mhc")
    TwoShot = mock.create_autospec(two_shot.TwoShotMHC)
    monkeypatch.setattr(two_shot, "TwoShotMHC", TwoShot)
    # the stand-in layers have no mHC weights to build the prenorm on
    monkeypatch.setattr(prenorm, "reason", lambda: "stand-in layers")

    def gather(out, obj, group=None):
        out[:] = [obj] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    caplog.set_level(logging.INFO)
    return instance


def _build_hop_kwargs(instance):
    calls = instance.build_hop.call_args_list
    assert len(calls) <= 1
    return calls[0].kwargs if calls else None


@pytest.mark.parametrize("heads, padded", SHAPES)
@pytest.mark.parametrize("form", FORMS)
def test_the_boundary_build_takes_this_directorys_hop_a(
    monkeypatch, caplog, hop, form, heads, padded
):
    """boundary.build at attention TP4 (at the MoE TP4 shape or not) / TP8, on a default
    start and with the sm107-only hop A / seam slots listed or "+" added: nothing raises,
    nothing reaches build_hop that this directory's runner lacks, and off Rubin each
    asked-for slot declines with one log; on Rubin they reach build_hop and the seam as
    before (a default start: the seam at the TP4 decode shape only)."""
    from sgl_nvidia_mega.deepseek_v41 import boundary, runtime

    extra = () if form == "default" else SM107_SLOTS + NEEDED
    if form == "listed":
        extra += tuple(runtime.SHIPPED_SLOTS)
    _start(monkeypatch, runtime, form, extra)
    bound = boundary.build(_model(heads, padded), CTX, GROUP)
    kw = _build_hop_kwargs(hop)
    sm107 = arch.directory() == "sm107"
    if "hop_a" in runtime.SLOTS:
        assert kw is not None and bound.hop_a is not None
        mine = _parameters(PACKAGE, arch.directory(), "runner", "Runner.build_hop")[0]
        assert set(kw) <= mine
    start = _requested(runtime, "hop_a_start_trigger", heads, padded)
    seam = _requested(runtime, "moe_seam", heads, padded)
    if sm107:
        if kw is not None:
            assert kw.get("hop_a_start_trigger", False) is start
            assert kw.get("seam", False) is (seam and "hop_b" in runtime.SLOTS)
        assert (bound._seam is not None) is seam
        # nothing declines on Rubin but the sm103-only slots the build asks for
        # (arch_takes: boundary.build asks runtime.takes for hop_tp8_cluster)
        sm103_only = [
            f"slot {s} declined: the sm103 kernel directory alone serves it, "
            "this GPU's kernel directory is sm107"
            for s in runtime.SM103_ONLY_SLOTS
        ]
        declined = [r.getMessage() for r in caplog.records]
        declined = [m for m in declined if "declin" in m]
        assert all(any(p in m for p in sm103_only) for m in declined), declined
    else:
        assert kw is None or not {"hop_a_start_trigger", "seam"} & set(kw)
        assert bound._seam is None
        assert _declines(caplog, "hop_a_start_trigger") == int(
            start and "hop_a" in runtime.SLOTS
        )
        assert _declines(caplog, "moe_seam") == int(seam)


def test_hop_a_and_the_seam_decline_themselves_off_rubin(hop, caplog):
    """The second line, behind the slot reads: hop_a.build and Boundaries asked for
    hop_a_start_trigger and the seam directly keep them off sm103's runner and modules
    (one log each), and pass them on Rubin."""
    from sgl_nvidia_mega.deepseek_v41.boundary import Boundaries, hop_a

    built, why = hop_a.build(
        _model(8), CTX, GROUP, hop_b=True, hop_a_start_trigger=True, seam=True
    )
    assert built is not None, why
    kw = _build_hop_kwargs(hop)
    bound = Boundaries(_model(8).model.layers, hop_a=built, seam=True)
    if arch.directory() == "sm107":
        assert kw["hop_a_start_trigger"] is True and kw["seam"] is True
        assert bound._seam is arch.kernel_module(SEAM_MODULE)
        assert _declines(caplog, "hop_a_start_trigger") == 0
        assert _declines(caplog, "moe_seam") == 0
    else:
        assert not {"hop_a_start_trigger", "seam"} & set(kw)
        assert bound._seam is None
        assert _declines(caplog, "hop_a_start_trigger") == 1
        assert _declines(caplog, "moe_seam") == 1


SEAM_MODULE = "moe.persistent_pair"


def test_the_seam_module_is_sm107s():
    # the seam's gates read arch.directory(): its kernels are sm107's only
    assert _has_module(SEAM_MODULE) is (arch.directory() == "sm107")
