"""Reads the pretrained model 會意 from its SJTL file (layout: BopoMola `tools/lib/export_sjtl.py`)."""
import hashlib
import struct

import numpy as np
import torch

HUIYI_SHA256 = "ee109fb284cbd5fea8db825752fec5b8a08deb6541d772dc682091e2c99c70d4"
HEADER = struct.Struct("<8s7I")
# Version 6: fusion parameters, two file hashes, the left-context length; then flags and K.
FUSION_BYTES = 32 + 32 + 16 + 96 + 32 + 4
PAD, UNK, BOS = 0, 1, 2


def tensor_shapes(n_layer, d, ctx, vocab):
    yield from (("emb", (vocab, d)), ("pos", (ctx, d)), ("lnf_w", (d,)), ("lnf_b", (d,)))
    for i in range(n_layer):
        for name, n_in, n_out in (
            ("ln1", 0, d),
            ("qkv", d, 3 * d),
            ("proj", d, d),
            ("ln2", 0, d),
            ("fc1", d, 4 * d),
            ("fc2", 4 * d, d),
        ):
            yield f"l{i}.{name}_w", (n_in, n_out) if n_in else (d,)
            yield f"l{i}.{name}_b", (n_out,)


def read(path, sha256=HUIYI_SHA256):
    """(configuration, tokens by id, tensors as float32). The last token is `<sep>`, the boundary token of version 6."""
    with open(path, "rb") as f:
        b = f.read()
    if hashlib.sha256(b).hexdigest() != sha256:
        raise ValueError(f"{path}: not the pinned file")
    magic, version, weights, n_layer, n_head, d, ctx, vocab = HEADER.unpack_from(b)
    at = HEADER.size + FUSION_BYTES
    flags, _ = struct.unpack_from("<2I", b, at)
    if (magic, version, weights, flags) != (b"SJTL0006", 6, 1, 1):
        raise ValueError(f"{path}: not an int8 SJTL0006 file with the boundary token")
    at += 8
    n_chars = vocab - 4
    tokens = ["<pad>", "<unk>", "<bos>", *(chr(c) for c in struct.unpack_from(f"<{n_chars}I", b, at)), "<sep>"]
    at += 4 * n_chars

    tensors = {}
    for name, shape in tensor_shapes(n_layer, d, ctx, vocab):
        n = int(np.prod(shape))
        if len(shape) == 2:
            q = np.frombuffer(b, np.int8, n, at).reshape(shape).astype(np.float32)
            scale = np.frombuffer(b, "<f4", shape[0], at + n).reshape(-1, 1)
            at += n + 4 * shape[0]
            tensors[name] = torch.from_numpy(q * scale)
        else:
            tensors[name] = torch.from_numpy(np.frombuffer(b, "<f4", n, at).copy())
            at += 4 * n
    if at != len(b):
        raise ValueError(f"{path}: {len(b) - at} trailing bytes")
    return dict(n_layer=n_layer, n_head=n_head, d=d, ctx=ctx), tokens, tensors
