# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash2 Domino draft's layer chain (sm103/draft/layers.py) at TP8 on 8
SM103 GPUs (GB300: two 4-GPU trays of one NVLink domain, multicast memory).

For every width the spec builds at K4 (block 5: 5-40 rows) and K7 (block 8: 8-64 rows),
five layers with a stand-in attention (a per-rank map of the conv-prepared input to the
W_UV output width):

- the chain's final hidden is within ``draft_hidden.rel`` (domino.NUMERICS) of an FP32
  evaluation of the same layers (FP32 weights, activations and all-reduces). SGLang's
  path (DFlashDecoderLayer with the grouped conv and BF16 all-reduces, modelled here in
  torch) is reported against the same yardstick, and the chain against it;
- a second eager run and a CUDA-graph replay equal the first run bit for bit;
- a chain over serving-sized mailboxes (the widest width's rows, one parity, as the
  spec builds them) equals it bit for bit too.

Weights: random draft-shaped ones, or the v2 draft's TP8 shards with ``--draft DIR``
(Kimi-K3.1-Dflash2-Preview-v2's model.safetensors). Run by hand, 8 ranks:

    srun -N2 --ntasks-per-node=4 python test/unit/test_kimi_k31_domino_draft_layers_gpu.py \
        [--draft /path/to/Kimi-K3.1-Dflash2-Preview-v2] [--x-std 0.02]

(torchrun's RANK / WORLD_SIZE / LOCAL_RANK work too). Under pytest (random weights) it
skips unless it runs as 8 ranks.
"""

import argparse
import os

import pytest
import torch
import torch.nn.functional as F

H, HEADS, INTER, GROUPS, TAPS, EPS = 7168, 96, 14336, 448, 2, 1e-5
LAYERS = 5
BLOCKS = {5: (1, 2, 4, 8), 8: (1, 2, 4, 8)}
BF = torch.bfloat16


def _env(*names):
    for name in names:
        if name in os.environ:
            return int(os.environ[name])
    return None


def _world():
    return _env("WORLD_SIZE", "SLURM_NTASKS")


class _Case:
    def __init__(self, draft, x_std):
        import torch.distributed as dist

        self.dist = dist
        self.rank = _env("RANK", "SLURM_PROCID")
        self.world = _world()
        self.local = _env("LOCAL_RANK", "SLURM_LOCALID")
        torch.cuda.set_device(self.local)
        self.dev = torch.device("cuda", self.local)
        if not dist.is_initialized():
            dist.init_process_group(
                "nccl", rank=self.rank, world_size=self.world, device_id=self.dev
            )
        self.group = dist.group.WORLD
        self.heads, self.inter = HEADS // self.world, INTER // self.world
        self.draft, self.x_std = draft, x_std

    def full(self, shape, seed, scale):
        g = torch.Generator(device=self.dev).manual_seed(seed)
        return (torch.randn(shape, generator=g, device=self.dev) * scale).to(BF)

    def layer(self, i):
        from sgl_nvidia_mega.kimi_k31.sm103.draft.chain import DraftLayerWeights

        r, inter, cols = self.rank, self.inter, self.heads * 128
        if self.draft:
            from safetensors import safe_open

            f = safe_open(f"{self.draft}/model.safetensors", "pt", device=str(self.dev))
            g = lambda k: f.get_tensor(f"layers.{i}.{k}").to(BF)  # noqa: E731
            gate = g("mlp.gate_proj.weight")[r * inter : (r + 1) * inter]
            up = g("mlp.up_proj.weight")[r * inter : (r + 1) * inter]
            return DraftLayerWeights(
                input_norm=g("input_layernorm.weight"),
                attn_conv_proj=g("attention_conv.kernel_projection.weight"),
                attn_conv_base=g("attention_conv.base_kernel"),
                fused_a=None,
                q_a_norm=None,
                q_b=None,
                kv_a_norm=None,
                kv_b=None,
                o_proj=g("self_attn.o_proj.weight")[
                    :, r * cols : (r + 1) * cols
                ].contiguous(),
                post_norm=g("post_attention_layernorm.weight"),
                mlp_conv_proj=g("mlp_conv.kernel_projection.weight"),
                mlp_conv_base=g("mlp_conv.base_kernel"),
                gate_up=torch.cat([gate, up]).contiguous(),
                down=g("mlp.down_proj.weight")[
                    :, r * inter : (r + 1) * inter
                ].contiguous(),
            )
        s = 1000 * (i + 1)
        o_full = self.full((H, HEADS * 128), s + 1, 0.02)
        gu_full = self.full((2, INTER, H), s + 2, 0.01)
        down_full = self.full((H, INTER), s + 3, 0.01)
        bases = []
        for seed in (s + 4, s + 5):
            base = torch.zeros(2, TAPS, H, device=self.dev)
            base[:, 0] = 1.0
            bases.append((base + self.full((2, TAPS, H), seed, 0.05).float()).to(BF))
        return DraftLayerWeights(
            input_norm=(1 + self.full((H,), s + 6, 0.1).float()).to(BF),
            attn_conv_proj=self.full((2 * TAPS * GROUPS, H), s + 7, 0.003),
            attn_conv_base=bases[0],
            fused_a=None,
            q_a_norm=None,
            q_b=None,
            kv_a_norm=None,
            kv_b=None,
            o_proj=o_full[:, r * cols : (r + 1) * cols].contiguous(),
            post_norm=(1 + self.full((H,), s + 8, 0.1).float()).to(BF),
            mlp_conv_proj=self.full((2 * TAPS * GROUPS, H), s + 9, 0.003),
            mlp_conv_base=bases[1],
            gate_up=torch.cat(
                [
                    gu_full[0, r * inter : (r + 1) * inter],
                    gu_full[1, r * inter : (r + 1) * inter],
                ]
            ).contiguous(),
            down=down_full[:, r * inter : (r + 1) * inter].contiguous(),
        )

    def final_norm(self):
        if self.draft:
            from safetensors import safe_open

            f = safe_open(f"{self.draft}/model.safetensors", "pt", device=str(self.dev))
            return f.get_tensor("norm.weight").to(BF)
        return (1 + self.full((H,), 99, 0.1).float()).to(BF)

    # ---- the layers' math: rounding = BF16 (SGLang's path) or FP32 (the yardstick)
    def attention(self, i, x):
        """Stand-in attention: rank r's slice of x, scaled per layer, at W_UV's width."""
        cols = self.heads * 128
        return x[:, self.rank * 64 : self.rank * 64 + cols] * (0.5 + 0.1 * i)

    def hook(self, i, x):
        return self.attention(i, x.float()).to(BF).contiguous()

    def evaluate(self, layers, final, x0, block, fp32):
        rd = (lambda t: t) if fp32 else (lambda t: t.to(BF))  # noqa: E731
        w32 = (lambda t: t.float()) if fp32 else (lambda t: t)  # noqa: E731

        def norm(x, w):
            xf = x.float()
            return rd(
                xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
            )

        def conv(x, delta, base, side):
            rows = x.shape[0]
            d = delta.float().view(rows, 2, TAPS, GROUPS)[:, side]
            c = base.float()[side].view(1, TAPS, GROUPS, 16) + d.unsqueeze(-1)
            xb = x.float().view(rows, GROUPS, 16)
            pos = torch.arange(rows, device=x.device) % block
            prev = torch.cat([torch.zeros_like(xb[:1]), xb[:-1]])
            out = c[:, 0] * xb + c[:, 1] * torch.where(
                (pos >= 1).view(-1, 1, 1), prev, 0
            )
            return rd(out.reshape(rows, H))

        def all_reduce(x):
            self.dist.all_reduce(x, group=self.group)
            return x

        residual = x0.float() if fp32 else x0.clone()
        h = norm(residual, layers[0].input_norm)
        for i, w in enumerate(layers):
            delta = F.linear(h, w32(w.attn_conv_proj))
            xa = conv(h, delta, w.attn_conv_base, 0)
            v = rd(self.attention(i, xa.float()))
            o = all_reduce(F.linear(v, w32(w.o_proj)))
            residual = rd(
                residual.float() + conv(o, delta, w.attn_conv_base, 1).float()
            )
            xp = norm(residual, w.post_norm)
            delta2 = F.linear(xp, w32(w.mlp_conv_proj))
            xm = conv(xp, delta2, w.mlp_conv_base, 0)
            g, u = F.linear(xm, w32(w.gate_up)).float().chunk(2, -1)
            d = all_reduce(F.linear(rd(F.silu(g) * u), w32(w.down)))
            residual = rd(
                residual.float() + conv(d, delta2, w.mlp_conv_base, 1).float()
            )
            h = norm(
                residual, layers[i + 1].input_norm if i + 1 < len(layers) else final
            )
        return h.float()

    def run(self):
        from sgl_nvidia_mega.kimi_k31.draft.domino import NUMERICS
        from sgl_nvidia_mega.kimi_k31.sm103.draft.layers import (
            DraftLayerChain,
            LayerComm,
            LayerShapes,
        )

        tol = NUMERICS.tolerances["draft_hidden.rel"]
        layers = [self.layer(i) for i in range(LAYERS)]
        final = self.final_norm()
        failures = []
        for block, requests in BLOCKS.items():
            widths = tuple(block * b for b in requests)
            shapes = LayerShapes(
                tp=self.world,
                rank=self.rank,
                block=block,
                widths=widths,
                heads=self.heads,
                inter=self.inter,
                eps=EPS,
            )
            comm = LayerComm(self.group, self.dev, self.world, self.rank, layers=LAYERS)
            chain = DraftLayerChain(shapes, layers, final, comm)
            serving_comm = LayerComm(
                self.group,
                self.dev,
                self.world,
                self.rank,
                layers=LAYERS,
                rows=max(widths),
                parities=1,
            )
            serving = DraftLayerChain(shapes, layers, final, serving_comm)
            for rows in widths:
                x0 = self.full((rows, H), 4242 + rows, self.x_std)
                out = torch.empty(rows, H, dtype=BF, device=self.dev)
                with torch.no_grad():
                    sglang = self.evaluate(layers, final, x0, block, fp32=False)
                    exact = self.evaluate(layers, final, x0, block, fp32=True)
                    chain.run(x0, out, 0, self.hook)
                    again = torch.empty_like(out)
                    chain.run(x0, again, 0, self.hook)
                    graph, s = torch.cuda.CUDAGraph(), torch.cuda.Stream()
                    replayed = torch.empty_like(out)
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        chain.run(x0, replayed, 0, self.hook)
                        with torch.cuda.graph(graph, stream=s):
                            chain.run(x0, replayed, 0, self.hook)
                    torch.cuda.current_stream().wait_stream(s)
                    replayed.zero_()
                    graph.replay()
                    sized = torch.empty_like(out)
                    serving.run(x0, sized, 0, self.hook)
                    torch.cuda.synchronize()
                rel = float((out.float() - exact).norm() / exact.norm())
                sglang_rel = float((sglang - exact).norm() / exact.norm())
                vs_sglang = float((out.float() - sglang).norm() / sglang.norm())
                key = f"block {block} rows {rows}"
                if self.rank == 0:
                    print(
                        f"{key}: vs FP32 {rel:.3e} (SGLang's BF16 path {sglang_rel:.3e}); "
                        f"vs SGLang's path {vs_sglang:.3e}",
                        flush=True,
                    )
                if rel > tol:
                    failures.append(f"{key}: {rel:.3e} > draft_hidden.rel {tol:.3e}")
                if not torch.equal(out, again):
                    failures.append(f"{key}: a second run differs")
                if not torch.equal(out, replayed):
                    failures.append(f"{key}: the graph replay differs")
                if not torch.equal(out, sized):
                    failures.append(f"{key}: the serving-sized mailboxes differ")
            del chain, comm, serving, serving_comm
            torch.cuda.synchronize()
            self.dist.barrier(group=self.group)
        return failures


@pytest.mark.skipif(
    (_world() or 0) != 8 or not torch.cuda.is_available(),
    reason="8 ranks over two GB300 trays (multicast memory); run by hand, see the docstring",
)
def test_domino_draft_layers_tp8():
    case = _Case(None, 1.0)
    failures = case.run()
    case.dist.destroy_process_group()  # every rank, before rank 0's store goes away
    assert not failures, failures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--draft", default=None, help="the v2 draft's directory (real weights)"
    )
    p.add_argument(
        "--x-std", type=float, default=1.0, help="the block embeddings' scale"
    )
    args = p.parse_args()
    case = _Case(args.draft, args.x_std)
    failures = case.run()
    case.dist.destroy_process_group()
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    print("PASSED", flush=True)
