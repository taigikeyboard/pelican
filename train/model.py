"""The language model: BopoMola's decoder (`tools/lib/tinylm.py` NumpyLM), in PyTorch.

Pre-LN Transformer, learned positions, GELU (tanh form), embedding tied to the output. Weight matrices are stored (in, out) and
applied as `x @ W + b`, the layout of the SJTL file and of `crates/tinylm`, so no tensor is transposed on the way in or out.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    n_layer: int
    n_head: int
    d: int
    ctx: int
    vocab: int
    dropout: float = 0.0
    lora: int = 0  # LoRA rank; 0 trains the matrices themselves

    def asdict(self):
        return asdict(self)


class Linear(nn.Module):
    """`x @ w + b`, plus a low-rank update `x @ a @ b_` when the rank is not 0 (the matrix itself is then frozen)."""

    def __init__(self, n_in, n_out, rank):
        super().__init__()
        self.w = nn.Parameter(torch.empty(n_in, n_out).normal_(0, 0.02), requires_grad=rank == 0)
        self.b = nn.Parameter(torch.zeros(n_out))
        if rank:
            self.lora_a = nn.Parameter(torch.empty(n_in, rank).normal_(0, 1 / math.sqrt(n_in)))
            self.lora_b = nn.Parameter(torch.zeros(rank, n_out))
        self.rank = rank

    def forward(self, x):
        y = x @ self.w + self.b
        return y + x @ self.lora_a @ self.lora_b if self.rank else y

    def merged(self):
        return self.w + self.lora_a @ self.lora_b if self.rank else self.w


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv, self.proj = Linear(c.d, 3 * c.d, c.lora), Linear(c.d, c.d, c.lora)
        self.fc1, self.fc2 = Linear(c.d, 4 * c.d, c.lora), Linear(4 * c.d, c.d, c.lora)
        self.n_head, self.dropout = c.n_head, c.dropout

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = (y.view(n, t, self.n_head, d // self.n_head).transpose(1, 2) for y in self.qkv(self.ln1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(n, t, d)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh")))

    def drop(self, x):
        return F.dropout(x, self.dropout, self.training)


class LM(nn.Module):
    """`emb_new` holds the rows added to a pretrained vocabulary: they train at their own rate, and in full under LoRA while the
    pretrained rows stay frozen."""

    def __init__(self, c, n_new=0):
        super().__init__()
        self.c = c
        self.emb = nn.Parameter(torch.empty(c.vocab - n_new, c.d).normal_(0, 0.02), requires_grad=c.lora == 0)
        self.emb_new = nn.Parameter(torch.empty(n_new, c.d).normal_(0, 0.02))
        self.pos = nn.Parameter(torch.empty(c.ctx, c.d).normal_(0, 0.02), requires_grad=c.lora == 0)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.lnf = nn.LayerNorm(c.d)

    def embedding(self):
        return torch.cat([self.emb, self.emb_new])

    def forward(self, ids):
        """(n, t) ids -> (n, t, vocab) logits of the next token."""
        emb = self.embedding()
        x = F.dropout(emb[ids] + self.pos[: ids.shape[1]], self.c.dropout, self.training)
        for layer in self.layers:
            x = layer(x)
        return self.lnf(x) @ emb.T

    def tensors(self):
        """The weights under their SJTL names, LoRA merged."""
        out = {"emb": self.embedding(), "pos": self.pos, "lnf_w": self.lnf.weight, "lnf_b": self.lnf.bias}
        for i, layer in enumerate(self.layers):
            for name, ln in (("ln1", layer.ln1), ("ln2", layer.ln2)):
                out |= {f"l{i}.{name}_w": ln.weight, f"l{i}.{name}_b": ln.bias}
            for name in ("qkv", "proj", "fc1", "fc2"):
                m = getattr(layer, name)
                out |= {f"l{i}.{name}_w": m.merged(), f"l{i}.{name}_b": m.b}
        return {k: v.detach().float().cpu().contiguous() for k, v in out.items()}

    @torch.no_grad()
    def load_tensors(self, tensors):
        """Loads tensors under their SJTL names; embedding rows past the pretrained ones go to `emb_new`."""
        emb, n = tensors["emb"], self.emb.shape[0]
        self.emb.copy_(emb[:n])
        self.emb_new.copy_(emb[n:])
        self.pos.copy_(tensors["pos"])
        self.lnf.weight.copy_(tensors["lnf_w"])
        self.lnf.bias.copy_(tensors["lnf_b"])
        for i, layer in enumerate(self.layers):
            for name, ln in (("ln1", layer.ln1), ("ln2", layer.ln2)):
                ln.weight.copy_(tensors[f"l{i}.{name}_w"])
                ln.bias.copy_(tensors[f"l{i}.{name}_b"])
            for name in ("qkv", "proj", "fc1", "fc2"):
                m = getattr(layer, name)
                m.w.copy_(tensors[f"l{i}.{name}_w"])
                m.b.copy_(tensors[f"l{i}.{name}_b"])


def quantized(tensors):
    """Every matrix through int8 and back: one symmetric scale per row, as SJTL stores it (BopoMola `latency.quantize_int8`)."""
    out = {}
    for name, w in tensors.items():
        if w.dim() == 2:
            scale = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
            w = (w / scale).round().clamp(-127, 127) * scale
        out[name] = w
    return out
