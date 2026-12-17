"""The weight file of the converter's language model (TSLM, version 1), read in Rust by `crates/tinylm`.

Little-endian: the magic `TSLM0001`; u32 layers, heads, width, context, vocabulary; u32 length and UTF-8 bytes of the
tokens in id order, joined by line ends; then the tensors in SJTL order (`sjtl.tensor_shapes`), a matrix as its int8
rows followed by one f32 scale per row, a vector as f32.
"""
import struct

import numpy as np
import torch

from sjtl import tensor_shapes

MAGIC = b"TSLM0001"
HEADER = struct.Struct("<8s6I")


def int8_rows(w):
    """(int8 rows, one symmetric scale per row), as SJTL stores them (BopoMola `latency.quantize_int8`)."""
    scale = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (w / scale).round().clamp(-127, 127).to(torch.int8), scale[:, 0]


def write(path, config, tokens, tensors):
    if any("\n" in t for t in tokens) or not len(set(tokens)) == len(tokens) == config["vocab"]:
        raise ValueError("tokens must be distinct, without line ends, one per vocabulary row")
    table = "\n".join(tokens).encode()
    with open(path, "wb") as f:
        f.write(HEADER.pack(MAGIC, *(config[k] for k in ("n_layer", "n_head", "d", "ctx", "vocab")), len(table)))
        f.write(table)
        for name, shape in tensor_shapes(config["n_layer"], config["d"], config["ctx"], config["vocab"]):
            w = tensors[name]
            if tuple(w.shape) != shape:
                raise ValueError(f"{name}: {tuple(w.shape)}, expected {shape}")
            if len(shape) == 2:
                q, scale = int8_rows(w)
                f.write(q.numpy().tobytes())
                f.write(scale.numpy().astype("<f4").tobytes())
            else:
                f.write(w.numpy().astype("<f4").tobytes())


def read(path):
    """(configuration, tokens by id, tensors as float64)."""
    with open(path, "rb") as f:
        b = f.read()
    magic, n_layer, n_head, d, ctx, vocab, length = HEADER.unpack_from(b)
    if magic != MAGIC:
        raise ValueError(f"{path}: not a {MAGIC.decode()} file")
    at = HEADER.size + length
    tokens = b[HEADER.size : at].decode().split("\n")
    tensors = {}
    for name, shape in tensor_shapes(n_layer, d, ctx, vocab):
        n = int(np.prod(shape))
        if len(shape) == 2:
            q = np.frombuffer(b, np.int8, n, at).reshape(shape)
            scale = np.frombuffer(b, "<f4", shape[0], at + n).reshape(-1, 1)
            at += n + 4 * shape[0]
            tensors[name] = torch.from_numpy(q.astype(np.float64) * scale)
        else:
            tensors[name] = torch.from_numpy(np.frombuffer(b, "<f4", n, at).astype(np.float64))
            at += 4 * n
    if at != len(b) or len(tokens) != vocab:
        raise ValueError(f"{path}: {len(b) - at} trailing bytes, {len(tokens)} tokens for {vocab} rows")
    return dict(n_layer=n_layer, n_head=n_head, d=d, ctx=ctx, vocab=vocab), tokens, tensors
