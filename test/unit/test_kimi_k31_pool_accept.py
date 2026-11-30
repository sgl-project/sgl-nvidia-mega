# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the corrector pool sampled accept's host side, from the sources (AST): no GPU, no torch, no
SGLang import.

- ``check_pool_shape`` serves blocks 5 / 8 with a pool of 2048 ids and nothing else; ``pool_boxes`` lays the rings out
  slot-major with request-major z (16 requests of one slot within one 2 MiB page); the decide's shared memory bound
  stays far below the 48 KiB default at 31 ranks; the box ring is deeper than a parity pair.
- the kernels' argument lists match the driver launch sizes and the grid index each ``__call__`` reads;
- the round and the ring slot come from the device counter inside both kernels; ``PoolAccept.run`` has no parity;
- the K = 16 / 32 kernels and host (``SampledStats``, ``SampledDecide``, ``SampledAccept`` and every helper they
  share) keep their pinned AST digests (of a form without the fields that differ between Python versions), so the
  pool build leaves them unchanged;
- ``BuiltK31Verify.prepare_sampled_accept`` builds ``PoolAccept`` for a pool of 2048, declines unary rows, other pool
  sizes and TP 1 with the cause logged, and keeps the selector build as before; ``sampled_accept`` hands a pool build
  the pool and refuses one without it;
- the DFlash runtime asks for a pool build exactly for a corrector without a selector, with the draft's
  ``pure_draft_prefix_len`` as its unary rows, and its accept passes row 0 of the candidates as the pool."""

from __future__ import annotations

import ast
import hashlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "kimi_k31"
SAMPLED = PACKAGE / "sm103" / "draft" / "sampled.py"
VERIFY_SPEC = PACKAGE / "verify_spec.py"
RUNTIME = PACKAGE / "dflash" / "runtime.py"


def _tree(path):
    return ast.parse(path.read_text())


def _top(path, name):
    return next(n for n in _tree(path).body if getattr(n, "name", None) == name)


def _method(path, class_name, name):
    return next(
        n for n in _top(path, class_name).body if getattr(n, "name", "") == name
    )


def _constants(path, names):
    """The module-level constants ``names`` of ``path`` (literal assignments, evaluated in order)."""
    scope = {}
    for node in _tree(path).body:
        if isinstance(node, ast.Assign):
            targets = {
                t.id
                for target in node.targets
                for t in ast.walk(target)
                if isinstance(t, ast.Name)
            }
            if targets & set(names):
                try:
                    exec(
                        compile(
                            ast.Module(body=[node], type_ignores=[]), str(path), "exec"
                        ),
                        scope,
                    )
                except NameError:
                    continue
    return {n: scope[n] for n in names}


def _exec(nodes, scope, path):
    exec(
        compile(ast.Module(body=list(nodes), type_ignores=[]), str(path), "exec"), scope
    )
    return scope


class PoolShapes(unittest.TestCase):
    def setUp(self):
        self.c = _constants(
            SAMPLED,
            (
                "BLOCKS",
                "POOL_TOPKS",
                "POOL_REC",
                "POOL_DEPTH",
                "POOL_STATS_SIZES",
                "POOL_DECIDE_SIZES",
            ),
        )
        scope = dict(self.c)
        self.fn = _exec(
            [
                _top(SAMPLED, n)
                for n in ("check_pool_shape", "pool_boxes", "pool_decide_shared")
            ],
            scope,
            SAMPLED,
        )

    def test_served_shapes(self):
        check = self.fn["check_pool_shape"]
        self.assertEqual(check(8, 2048), (8, 7, 2048))
        self.assertEqual(check(5, 2048), (5, 4, 2048))
        for block, topk in ((8, 16), (8, 32), (8, 1024), (8, 4096), (6, 2048)):
            with self.subTest(block=block, topk=topk), self.assertRaises(ValueError):
                check(block, topk)

    def test_ring_layout_and_sizes(self):
        depth, rec = self.c["POOL_DEPTH"], self.c["POOL_REC"]
        self.assertGreater(depth, 2)  # a ring, not a parity pair
        self.assertEqual(depth & (depth - 1), 0)  # the slot is round & (depth - 1)
        self.assertEqual(rec % 2, 0)  # the decide polls the records two elements a load
        self.assertGreaterEqual(rec, 9)  # 8 stats words and z at the draft
        records, z, decisions = self.fn["pool_boxes"](16, 64 * 8, 8, 2048)
        self.assertEqual(records, (depth, 16, 512, rec))
        self.assertEqual(z, (depth, 64, 7, 2048))
        self.assertEqual(decisions, (depth, 64, 2))
        per_request = 7 * 2048 * 8
        self.assertEqual(per_request, 114688)  # 112 KiB of z a request and slot
        self.assertLessEqual(
            16 * per_request, 2 << 20
        )  # bs <= 16 of a slot in one 2 MiB page
        self.assertEqual(64 * per_request, 7340032)  # 7.3 MB a slot at 64 requests
        for tp in (2, 4, 8, 16, 31):
            with self.subTest(tp=tp):
                self.assertLess(self.fn["pool_decide_shared"](tp, 8, 2048), 48 << 10)
        self.assertEqual(self.fn["pool_decide_shared"](16, 8, 2048), 8192 + 5120 + 1024)

    def test_argument_lists_match_the_launch(self):
        """Each kernel unpacks as many scalars as its driver launch passes, addresses first, and its __call__'s
        grid reads the row / request count's position."""
        for cls, sizes, grid_name in (
            ("PoolStats", self.c["POOL_STATS_SIZES"], "rows"),
            ("PoolDecide", self.c["POOL_DECIDE_SIZES"], "requests"),
        ):
            with self.subTest(cls):
                kernel = _method(SAMPLED, cls, "kernel")
                names = []
                for node in ast.walk(kernel):
                    if (
                        isinstance(node, ast.Assign)
                        and isinstance(node.value, (ast.Name, ast.Subscript))
                        and ast.unparse(node.value).startswith("args")
                    ):
                        target = node.targets[0]
                        elts = (
                            target.elts if isinstance(target, ast.Tuple) else [target]
                        )
                        names += [e.id for e in elts]
                self.assertEqual(len(names), len(sizes))
                self.assertEqual(
                    sizes, tuple(sorted(sizes, reverse=True))
                )  # 8-byte addresses first
                call = ast.unparse(_method(SAMPLED, cls, "__call__"))
                self.assertIn(f"args[{names.index(grid_name)}]", call)
                factory = ast.unparse(_top(SAMPLED, f"compile_pool_{cls[4:].lower()}"))
                addresses, values = sizes.count(8), sizes.count(4)
                self.assertIn(f"(address,) * {addresses}", factory)
                self.assertIn(f"(value,) * {values}", factory)


def _has_statement(function, code):
    """Whether ``function`` (an AST) holds the statement ``code``, compared as ASTs (no source text: unparse
    prints differently across Python versions)."""
    want = ast.dump(ast.parse(code).body[0])
    return any(
        ast.dump(node) == want
        for node in ast.walk(function)
        if isinstance(node, ast.stmt)
    )


class RoundFromTheDevice(unittest.TestCase):
    def test_slot_and_round_are_read_inside_the_kernels(self):
        stats = _method(SAMPLED, "PoolStats", "kernel")
        decide = _method(SAMPLED, "PoolDecide", "kernel")
        for function, code in (
            (stats, "rd, seed = ctr[0], ctr[1]"),
            (stats, "ctr[2] = rd"),
            (decide, "rd = ctr[2]"),
            (decide, "ctr[0] = ctr[0] + Int64(1)"),
            (stats, "slot = rd & Int64(POOL_DEPTH - 1)"),
            (decide, "slot = rd & Int64(POOL_DEPTH - 1)"),
        ):
            with self.subTest(code):
                self.assertTrue(_has_statement(function, code))

    def test_the_host_picks_no_box(self):
        accept = _top(SAMPLED, "PoolAccept")
        names = {
            n.attr
            if isinstance(n, ast.Attribute)
            else getattr(n, "id", getattr(n, "arg", None))
            for n in ast.walk(accept)
        }
        self.assertNotIn("parity", names)
        run = next(n for n in accept.body if getattr(n, "name", "") == "run")
        self.assertEqual(
            [a.arg for a in run.args.args],
            ["self", "logits", "temperatures", "candidates", "pool", "q_rows"],
        )


# Digests (sha256 of _stable, first 16 hex) of the K = 16 / 32 path: the pool build must not change it. A
# deliberate change to that path re-validates it on the GPU and re-pins here.
SELECTOR_PATH = {
    "_canon": "68ada36da15ec668",
    "mulhilo": "177c38f26ddef99a",
    "shared_or": "272ed7c74c48e035",
    "atomic_add": "ceb5e95f1f1d7033",
    "multicast_element": "c00cdc243b324084",
    "store_element": "808179001e439cdb",
    "load_elements": "739309edda376886",
    "fetch_elements": "74e13ca6d9218d3b",
    "poll_round": "e5172fe0d599fb45",
    "philox": "d3f43120cfe9829a",
    "pick": "4fbfdf11b4703ca4",
    "gumbel": "12c39e18237fd2bf",
    "uniform": "a67fdfe20335f0fa",
    "lse_merge": "c9565962f068bbf1",
    "gtensor": "3235cef2d5de0a87",
    "load_four": "5e31a5256b07f1c8",
    "takes": "51aab6e2e6f4ea75",
    "check_shape": "8245cc18709894f1",
    "SampledStats": "fc19da9c2c451330",
    "SampledDecide": "e940aa9a92f96f84",
    "compile_sampled_stats": "c28a43cd67ebef13",
    "compile_sampled_decide": "959579b1ad155c7f",
    "_DriverLaunch": "eaf3794e7abdbcb8",
    "SampledAccept": "67f05d722f1eafd0",
    "Rank0Broadcast": "4cfd7bf2fd6a5195",
    "compile_rank0_broadcast": "3d8d40f6d7d9300c",
    "Rank0Bcast": "0a8869b5baaa74c5",
}
# AST fields that differ between Python versions without a change of the code (expression contexts, the u-prefix
# kind of a constant, type comments, 3.12's type parameters).
_VERSION_FIELDS = {"ctx", "kind", "type_comment", "type_params"}


def _stable(node):
    """A nested-list form of ``node`` without the version-dependent fields."""
    if isinstance(node, ast.AST):
        return [type(node).__name__] + [
            [f, _stable(getattr(node, f, None))]
            for f in node._fields
            if f not in _VERSION_FIELDS
        ]
    if isinstance(node, list):
        return [_stable(x) for x in node]
    return repr(node)


def _definitions(source):
    return {
        n.name: _stable(n)
        for n in ast.parse(source).body
        if getattr(n, "name", None) in SELECTOR_PATH
    }


class SelectorPathUnchanged(unittest.TestCase):
    def test_selector_kernels_and_host_are_unchanged(self):
        now = _definitions(SAMPLED.read_text())
        got = {
            name: hashlib.sha256(repr(tree).encode()).hexdigest()[:16]
            for name, tree in now.items()
        }
        self.assertEqual(got, SELECTOR_PATH)
        c = _constants(
            SAMPLED, ("TOPKS", "BLOCKS", "REC", "STATS_SIZES", "DECIDE_SIZES", "RING")
        )
        self.assertEqual(
            c,
            {
                "TOPKS": (16, 32),
                "BLOCKS": (5, 8),
                "REC": 24,
                "STATS_SIZES": (8,) * 8 + (4,) * 4,
                "DECIDE_SIZES": (8, 8, 8, 4) + (8,) * 8 + (4,),
                "RING": 4,
            },
        )


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, message, *args):
        self.lines.append(message % args)


class _Built:
    def __init__(self, kind, args, kwargs):
        self.kind, self.args, self.kwargs = kind, args, kwargs
        self.topk = kwargs["topk"]
        self.launch_mode = "driver/raw"
        self.ran = []

    def run(self, *args):
        self.ran.append(args)
        return "out"


class VerifySpecPrepare(unittest.TestCase):
    def setUp(self):
        self.log = _Log()
        sampled = types.ModuleType("pool_test.sm103.draft.sampled")
        sampled.SLICE, sampled.TOPKS, sampled.POOL_TOPKS = 1024, (16, 32), (2048,)
        sampled.SampledAccept = lambda *a, **k: _Built("selector", a, k)
        sampled.PoolAccept = lambda *a, **k: _Built("pool", a, k)
        self.parallel = types.SimpleNamespace(
            tp_size=16, tp_rank=3, tp_group=types.SimpleNamespace(device_group="group")
        )
        context = types.ModuleType("sglang.srt.runtime_context")
        context.get_parallel = lambda: self.parallel
        modules = {
            "pool_test": types.ModuleType("pool_test"),
            "pool_test.sm103": types.ModuleType("pool_test.sm103"),
            "pool_test.sm103.draft": types.ModuleType("pool_test.sm103.draft"),
            sampled.__name__: sampled,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            context.__name__: context,
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        torch = types.SimpleNamespace(
            device=lambda kind, index: (kind, index),
            cuda=types.SimpleNamespace(current_device=lambda: 0),
        )
        scope = {"__package__": "pool_test", "logger": self.log, "torch": torch}
        nodes = [
            _method(VERIFY_SPEC, "BuiltK31Verify", n)
            for n in ("prepare_sampled_accept", "sampled_accept", "sampled_accept_fits")
        ]
        self.fn = _exec(nodes, scope, VERIFY_SPEC)

    def _built(self, query_width=8):
        return types.SimpleNamespace(
            query_width=query_width,
            _sampled=None,
            _sampled_pool=False,
            _sampled_logged=False,
            _sampled_deadline_ns=7,
            _count_round=lambda path: None,
        )

    def _prepare(self, built, **kwargs):
        args = dict(vocab_size=163840, softcap=None, shard_width=10240, seed=5)
        return self.fn["prepare_sampled_accept"](built, **args, **kwargs)

    def test_a_corrector_pool_builds_the_pool_accept(self):
        for query_width, block in ((8, 8), (5, 5)):
            with self.subTest(query_width=query_width):
                built = self._built(query_width)
                self.assertTrue(self._prepare(built, topk=2048, pool=True, unary=0))
                self.assertEqual(built._sampled.kind, "pool")
                self.assertTrue(built._sampled_pool)
                kwargs = built._sampled.kwargs
                self.assertEqual(
                    (kwargs["block"], kwargs["topk"], kwargs["width"]),
                    (block, 2048, 10240),
                )
                self.assertEqual(built._sampled.args, ("group", ("cuda", 0), 3, 16))
                self.assertEqual(
                    (kwargs["vocab"], kwargs["seed"], kwargs["deadline_ns"]),
                    (163840, 5, 7),
                )

    def test_what_the_pool_kernels_do_not_serve_declines_with_its_cause(self):
        for name, kwargs, cause in (
            ("unary rows", dict(topk=2048, pool=True, unary=1), "1 unary rows"),
            ("pool size", dict(topk=1024, pool=True, unary=0), "corrector pool 1024"),
            (
                "selector width as a pool",
                dict(topk=16, pool=True, unary=0),
                "corrector pool 16",
            ),
            (
                "shard width",
                dict(topk=2048, pool=True, unary=0, shard_width=10000),
                "shard width 10000",
            ),
        ):
            with self.subTest(name):
                del self.log.lines[:]
                built = self._built()
                args = dict(vocab_size=163840, softcap=None, shard_width=10240, seed=5)
                args.update(kwargs)
                self.assertFalse(self.fn["prepare_sampled_accept"](built, **args))
                self.assertIsNone(built._sampled)
                self.assertFalse(built._sampled_pool)
                (line,) = self.log.lines
                self.assertIn("sampled accept off", line)
                self.assertIn(cause, line)
        self.parallel.tp_size = 1
        built = self._built()
        self.assertFalse(self._prepare(built, topk=2048, pool=True))
        self.assertIsNone(built._sampled)

    def test_the_selector_build_is_as_before(self):
        built = self._built()
        self.assertTrue(self._prepare(built, topk=16))
        self.assertEqual(built._sampled.kind, "selector")
        self.assertFalse(built._sampled_pool)
        self.assertFalse(
            self._prepare(self._built(), topk=2048)
        )  # a pool width without pool=True

    def test_sampled_accept_hands_the_pool_to_a_pool_build(self):
        built = self._built()
        self._prepare(built, topk=2048, pool=True)
        call = dict(
            logits="L",
            temperatures="T",
            candidates="C",
            candidate_ids="IDS",
            q_rows="Q",
        )
        with self.assertRaisesRegex(ValueError, "needs the pool"):
            self.fn["sampled_accept"](built, **call)
        self.assertEqual(self.fn["sampled_accept"](built, **call, pool="POOL"), "out")
        self.assertEqual(built._sampled.ran, [("L", "T", "C", "POOL", "Q")])
        self.assertTrue(
            any("sampled accept active (pool 2048" in line for line in self.log.lines)
        )
        selector = self._built()
        self._prepare(selector, topk=32)
        self.fn["sampled_accept"](selector, **call, pool=None)
        self.assertEqual(selector._sampled.ran, [("L", "T", "C", "IDS", "Q")])


class RuntimeWiring(unittest.TestCase):
    def setUp(self):
        self.spec = types.SimpleNamespace(speculative_domino_candidate_pool_size=2048)
        scope = {
            "get_spec": lambda: self.spec,
            "unwrap_lora_layer": lambda layer: layer,
            "torch": types.SimpleNamespace(initial_seed=lambda: 11),
            "Optional": None,
        }
        nodes = [
            _method(RUNTIME, "K31DFlashRuntime", n)
            for n in (
                "_prepare_megakernel_sampled_accept",
                "_candidate_width",
                "_candidate_pool",
            )
        ]
        for node in nodes:
            node.returns = (
                None  # the annotations name typing objects this scope does not import
            )
        self.fn = _exec(nodes, scope, RUNTIME)

    def _runtime(self, *, selector, corrector, unary):
        asked = []
        built = types.SimpleNamespace(
            prepare_sampled_accept=lambda **kw: asked.append(kw) or True
        )
        cls = type(
            "Runtime",
            (),
            {
                n: self.fn[n]
                for n in self.fn
                if n.startswith("_") and callable(self.fn[n])
            },
        )
        runtime = cls()
        runtime.__dict__.update(
            _target=built,
            _target_logits_processor=types.SimpleNamespace(
                vocab_size=163840, final_logit_softcapping=0.0
            ),
            _plain_deferral_refused=lambda consumer: False,
            _arm_plain_deferral=lambda consumer: None,
            _target_model=types.SimpleNamespace(
                lm_head=types.SimpleNamespace(
                    num_embeddings_per_partition=10240,
                    shard_indices=types.SimpleNamespace(org_vocab_start_index=0),
                )
            ),
            selector=types.SimpleNamespace(top_k=16) if selector else None,
            _corrector=object() if corrector else None,
            draft_model=types.SimpleNamespace(
                draft_config=types.SimpleNamespace(pure_draft_prefix_len=unary)
            ),
        )
        return runtime, built, asked

    def test_a_corrector_asks_for_a_pool_build_with_its_unary_rows(self):
        for unary, expected in ((0, 0), (None, 0), (2, 2)):
            with self.subTest(unary=unary):
                runtime, built, asked = self._runtime(
                    selector=False, corrector=True, unary=unary
                )
                self.assertIs(runtime._prepare_megakernel_sampled_accept(), built)
                (kw,) = asked
                self.assertEqual(
                    (kw["topk"], kw["pool"], kw["unary"]), (2048, True, expected)
                )
                self.assertEqual(
                    (kw["vocab_size"], kw["softcap"], kw["shard_width"], kw["seed"]),
                    (163840, None, 10240, 11),
                )

    def test_a_selector_asks_for_its_top_k_without_a_pool(self):
        for corrector in (False, True):
            with self.subTest(corrector=corrector):
                runtime, _, asked = self._runtime(
                    selector=True, corrector=corrector, unary=3
                )
                runtime._prepare_megakernel_sampled_accept()
                (kw,) = asked
                self.assertEqual((kw["topk"], kw["pool"], kw["unary"]), (16, False, 0))

    def test_a_corrector_without_a_pool_asks_for_nothing(self):
        self.spec.speculative_domino_candidate_pool_size = 0
        runtime, _, asked = self._runtime(selector=False, corrector=True, unary=0)
        self.assertIsNone(runtime._prepare_megakernel_sampled_accept())
        self.assertEqual(asked, [])

    def test_the_accept_passes_row_0_of_the_candidates_as_the_pool(self):
        accept = _method(RUNTIME, "K31DFlashRuntime", "_accept")
        calls = [
            n
            for n in ast.walk(accept)
            if isinstance(n, ast.Call)
            and ast.unparse(n.func) == "sampled.sampled_accept"
        ]
        (call,) = calls
        keywords = {k.arg: ast.dump(k.value) for k in call.keywords}
        expression = lambda code: ast.dump(ast.parse(code, mode="eval").body)
        self.assertEqual(
            keywords["pool"],
            expression(
                "selector_candidate_ids[:, 0] if self._candidate_pool() else None"
            ),
        )
        self.assertEqual(
            keywords["candidate_ids"], expression("selector_candidate_ids")
        )
        self.assertEqual(keywords["q_rows"], expression("selector_q_rows"))

    def test_the_unary_rows_read_is_declared(self):
        reads = ast.literal_eval(
            next(
                n.value
                for n in _tree(RUNTIME).body
                if isinstance(n, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "SGLANG_READS"
                    for t in n.targets
                )
            )
        )
        self.assertIn("pure_draft_prefix_len", reads["srt/speculative/dflash_utils.py"])


if __name__ == "__main__":
    unittest.main()


class ReviewFixes(unittest.TestCase):
    """The review's fixes stay in place: min-p declines the megakernel sampled accept (SGLang's accept truncates
    with it), a head shard that does not start at rank x width declines the build, the pool stats release their z
    elements at system scope, and a corrupted pool record fail-stops."""

    ROOT = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "kimi_k31"

    def test_min_p_declines(self):
        tree = ast.parse((self.ROOT / "dflash" / "runtime.py").read_text())
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertIn("need_min_p_sampling", attrs)
        text = (self.ROOT / "dflash" / "runtime.py").read_text()
        self.assertEqual(
            text.count("need_min_p_sampling"), 3
        )  # SGLANG_READS, the dispatch, the decline cause

    def test_vocab_start_is_checked(self):
        tree = ast.parse((self.ROOT / "verify_spec.py").read_text())
        fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "prepare_sampled_accept"
        )
        self.assertIn("vocab_start", [a.arg for a in fn.args.kwonlyargs])
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        self.assertIn("vocab_start", names)

    def test_release_and_fail_stop(self):
        text = (self.ROOT / "sm103" / "draft" / "sampled.py").read_text()
        self.assertIn('return "fence.release.sys;"', text)
        self.assertEqual(
            text.count(" fence_release_sys()\n"), 1
        )  # the call (the def line ends with ":")
        self.assertEqual(text.count("fail_stop()"), 1)


class GreedyAndTruncatedBatchesDecline(unittest.TestCase):
    """_megakernel_sampled_unfit: an all-greedy batch, any greedy row (SGLang: top_k = 1), top-k, top-p and min-p
    decline the megakernel sampled accept with a cause; a plain sampled batch is served."""

    def _fn(self):
        tree = ast.parse((ReviewFixes.ROOT / "dflash" / "runtime.py").read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "K31DFlashRuntime"
        )
        fn = next(
            n for n in cls.body if getattr(n, "name", "") == "_megakernel_sampled_unfit"
        )
        fn.returns = None
        scope = {}
        exec(
            compile(ast.Module(body=[fn], type_ignores=[]), "runtime.py", "exec"), scope
        )
        return scope["_megakernel_sampled_unfit"]

    def test_causes(self):
        fn = self._fn()
        base = dict(
            is_all_greedy=False,
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
        )
        self.assertIsNone(fn(None, types.SimpleNamespace(**base)))
        for flag, word in (
            ("is_all_greedy", "greedy"),
            ("need_top_k_sampling", "top_k = 1"),
            ("need_top_p_sampling", "top-p"),
            ("need_min_p_sampling", "min-p"),
        ):
            with self.subTest(flag=flag):
                self.assertIn(
                    word, fn(None, types.SimpleNamespace(**{**base, flag: True}))
                )
