# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shared (architecture-agnostic) modules read the fields and methods of the objects
that each architecture directory's classes build (``slot.gemm``, ``slot.router``, the
hop runners, ...). A class that both directories define at the same path is one object
to the shared code, so a member the shared code reads must exist on both, or the read
must sit behind a slot that only the defining directory builds.

test_deepseek_v41_arch_entry_signatures.py checks the calls into the directories' modules
but not the members of the objects they return. Stand-ins of those objects carry every
member a test gives them, which is how a read of the sm103-only
``RoutedExpertGemm.router_2stage_spec`` (slot router_2stage_quant) crashed the Rubin
build. This test reads the sources only (no import of either directory, no stand-in):

* a pair is a class defined at the same relative path with the same name in sm103 and
  sm107; its members are the class body's names (fields, methods, properties), every
  ``self.<name>`` it assigns, and those of its bases defined in the same file;
* a member of one side only that a shared module reads as ``<expr>.<name>`` fails unless
  ONE_SIDED names the slot that keeps the read off the other directory, and that slot's
  ``SLOT_ARCHES`` is exactly the defining directory. Reads of a shared class's own
  ``self.<name>`` (assigned in that class) are not reads of a pair member.
ONE_SIDED must stay exact: an entry no longer found fails too.
"""

import ast
from pathlib import Path

from sgl_nvidia_mega.deepseek_v41 import arch, runtime

PACKAGE = Path(arch.__file__).resolve().parent
ARCH_DIRS = ("sm103", "sm107")

_GEMM = "moe/routed_expert_gemm.py::RoutedExpertGemm"
# (pair "path::Class", member) -> the slot whose build is the only way the shared code
# reaches the read; the member is defined only in that slot's SLOT_ARCHES directory.
ONE_SIDED = {
    # sm107's: hasattr(gemm, "bind_persistent") in moe.routed.build_layers
    (_GEMM, "bind_persistent"): "moe_persistent",
    # sm107's: _bind_front calls them only after getattr(gemm, "bind_front"), and only
    # a bound front router makes the _FrontTopK that front_and_gemms serves
    (_GEMM, "check_front"): "moe_front",
    (_GEMM, "front_and_gemms"): "moe_front",
    # sm103's: bound / called only where the 2-stage router built (router_2stage)
    (_GEMM, "bind_router_2stage"): "router_2stage_quant",
    (_GEMM, "router_2stage_quant_and_gemms"): "router_2stage_quant",
}
# (pair, member) -> why the shared reads of that name are not reads of the pair's member
NOT_PAIR = {
    (_GEMM, "join_seam"): "moe/step.py calls MoeSlot.join_seam (moe/routed.py), which "
    "probes the gemm with getattr",
    (_GEMM, "shape"): "torch tensors' .shape; no shared module reads a gemm's shape",
    ("hc_coeff.py::HcCoeff", "stages"): "draft_step.py reads the draft layer list "
    "(lm.stages)",
}


def _members(tree, name, seen=None):
    """Body names, methods and every ``self.<x>`` assignment of class ``name`` (and of
    its bases defined in the same module)."""
    seen = seen or set()
    if name in seen:
        return set()
    seen.add(name)
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None
    )
    if cls is None:
        return set()
    out = set()
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out.add(node.target.id)
    for node in ast.walk(cls):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for t in targets:
            for el in t.elts if isinstance(t, ast.Tuple) else [t]:
                if (
                    isinstance(el, ast.Attribute)
                    and isinstance(el.value, ast.Name)
                    and el.value.id == "self"
                ):
                    out.add(el.attr)
    for base in cls.bases:
        if isinstance(base, ast.Name):
            out |= _members(tree, base.id, seen)
    return out


def pairs():
    """{"rel::Class": {"sm103": members, "sm107": members}} for every class both
    directories define at the same relative path."""
    out = {}
    for path in sorted((PACKAGE / "sm103").rglob("*.py")):
        rel = path.relative_to(PACKAGE / "sm103").as_posix()
        other = PACKAGE / "sm107" / rel
        if not other.exists():
            continue
        trees = {d: ast.parse((PACKAGE / d / rel).read_text()) for d in ARCH_DIRS}
        names = [
            {n.name for n in trees[d].body if isinstance(n, ast.ClassDef)}
            for d in ARCH_DIRS
        ]
        for cls in sorted(names[0] & names[1]):
            out[f"{rel}::{cls}"] = {d: _members(trees[d], cls) for d in ARCH_DIRS}
    return out


def _own_fields(tree):
    """{class name: its self.<x> assignments} for the shared module's classes."""
    return {
        n.name: _members(tree, n.name)
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
    }


def shared_reads():
    """{member name: ["rel:line", ...]} of every attribute read in the shared modules,
    leaving out a class's reads of its own ``self.<x>``."""
    reads = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel.split("/")[0] in ARCH_DIRS:
            continue
        tree = ast.parse(path.read_text())
        own = _own_fields(tree)
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] + [tree]:
            mine = own.get(getattr(cls, "name", None), set())
            body = cls.body
            for stmt in body:
                if cls is tree and isinstance(stmt, ast.ClassDef):
                    continue  # walked as its own class
                for node in ast.walk(stmt):
                    if not (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.ctx, ast.Load)
                    ):
                        continue
                    if (
                        isinstance(node.value, ast.Name)
                        and node.value.id == "self"
                        and node.attr in mine
                    ):
                        continue
                    reads.setdefault(node.attr, set()).add(f"{rel}:{node.lineno}")
    return reads


def findings():
    """{(pair, member): (defining directory, sorted read sites)} for every one-sided
    member the shared modules read."""
    reads = shared_reads()
    out = {}
    for pair, sides in pairs().items():
        for d, other in (("sm103", "sm107"), ("sm107", "sm103")):
            for member in sorted(sides[d] - sides[other]):
                if member in reads:
                    out[(pair, member)] = (d, sorted(reads[member]))
    return out


def test_one_sided_members_read_by_shared_code_are_gated():
    found = findings()
    unexplained = {
        k: v for k, v in found.items() if k not in ONE_SIDED and k not in NOT_PAIR
    }
    assert not unexplained, (
        "one-sided pair members read by shared modules:\n"
        + "\n".join(
            f"  {pair}.{m} (only {d}): {', '.join(sites[:4])}"
            for (pair, m), (d, sites) in sorted(unexplained.items())
        )
    )
    stale = sorted((set(ONE_SIDED) | set(NOT_PAIR)) - set(found))
    assert not stale, f"ONE_SIDED / NOT_PAIR entries no longer found: {stale}"
    for (pair, member), slot in ONE_SIDED.items():
        d = found[(pair, member)][0]
        assert runtime.slot_arches(slot) == frozenset({d}), (
            f"{pair}.{member} is defined in {d} only, but its gate slot {slot} serves "
            f"{sorted(runtime.slot_arches(slot))}"
        )


def test_routed_expert_gemm_pair_is_seen():
    """The pair the shared MoE path holds as ``slot.gemm`` is in the inventory."""
    assert "moe/routed_expert_gemm.py::RoutedExpertGemm" in pairs()
