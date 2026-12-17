"""Writes a trained run as the int8 file the converter reads (`tslm.py`), and the log-likelihoods the Rust forward
pass must reproduce.

    uv run --project train python train/export.py <run name> <out.tslm> <parity.json>
    uv run --project train python train/export.py --tiny crates/tinylm/tests/tiny.tslm crates/tinylm/tests/tiny.json

The likelihoods come from PyTorch in float64 over the int8 weights read back from the file. `--tiny` writes a small
random model instead, committed so the Rust reader, forward pass and search are tested without the real weights.
"""
import argparse
import json
import random
from pathlib import Path

import torch

import tslm
from data import Vocab
from model import LM, Config, quantized
from train import BUILD, sha256

# (first token, units). Hand-written: word and script choice, a kept word, a boundary, an unknown character.
TEXTS = [
    ("<bos>", "我 beh4 去 台 北 <sep>"),
    ("<bos>", "我 欲 去 台 北 <sep>"),
    ("<bos>", "i1 e5 朋 友 ma7 tsin1 好 <sep> li2 leh4 <sep>"),
    ("<han>", "伊 的 朋 友 嘛 真 好 <sep>"),
    ("<han>", "今 仔 日 天 氣 誠 好 <sep>"),
    ("<bos>", "gua2 kah4 <roman> 去 看 電 影 <sep>"),
    ("<bos>", "\N{SNOWMAN} 我 <sep>"),
]
TINY_TOKENS = [
    *("<pad>", "<unk>", "<bos>", "<sep>", "<han>", "<roman>"),
    *"我去看電影愛啊的台灣大",
    *("gua2", "ai3", "e5", "ah4", "khi3", "tai5", "uan5"),
]


def texts(tokens, lengths):
    """`TEXTS` and pseudo-random units of the given lengths, past the context too."""
    rng = random.Random(1)
    return TEXTS + [("<bos>", " ".join(rng.choice(tokens[3:]) for _ in range(n))) for n in lengths]


@torch.no_grad()
def log_likelihood(model, ids, ctx):
    """Natural log; text over the context in pieces with one token of overlap."""
    total = 0.0
    for at in range(0, len(ids) - 1, ctx):
        piece = torch.tensor(ids[at : at + ctx + 1])
        lp = model(piece[None, :-1])[0].log_softmax(-1)
        total += lp.gather(1, piece[1:, None]).sum().item()
    return total


def write(config, tokens, tensors, lengths, out, parity):
    tslm.write(out, config, tokens, tensors)
    read_config, read_tokens, read = tslm.read(out)
    assert (read_config, read_tokens) == (config, tokens)
    for name, w in quantized(tensors).items():
        assert torch.allclose(read[name].float(), w, rtol=1e-6, atol=0), name
    model = LM(Config(**config)).double().eval()
    model.load_tensors(read)
    vocab = Vocab(tokens)
    rows = [
        {"first": first, "units": units, "ll": log_likelihood(model, [vocab.ids[first], *vocab.encode(units)], config["ctx"])}
        for first, units in texts(tokens, lengths)
    ]
    with open(parity, "w", encoding="utf-8") as f:
        json.dump({"sha256": sha256(out), "texts": rows}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{out}: SHA-256 {sha256(out)}; {parity}: {len(rows)} texts")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", nargs="?")
    p.add_argument("out", type=Path)
    p.add_argument("parity", type=Path)
    p.add_argument("--tiny", action="store_true")
    args = p.parse_args()
    if args.tiny == bool(args.run):
        p.error("give a run name or --tiny")
    if args.tiny:
        torch.manual_seed(1)
        # A width that is no multiple of the Rust panels' 16 columns, and a context the texts run past.
        config = Config(n_layer=2, n_head=3, d=24, ctx=8, vocab=len(TINY_TOKENS))
        model = LM(config)
        with torch.no_grad():
            for w in model.parameters():
                # Random weights at their training scale give a flat distribution: nothing for a test to tell apart.
                w.normal_(0, 0.5)
        write(tslm_config(config.asdict()), TINY_TOKENS, model.tensors(), (7, 8, 9, 30), args.out, args.parity)
        return
    saved = torch.load(BUILD / "lm/runs" / args.run / "model.pt", weights_only=True)
    write(tslm_config(saved["config"]), saved["tokens"], saved["tensors"], (63, 64, 65, 150), args.out, args.parity)


def tslm_config(config):
    return {k: config[k] for k in ("n_layer", "n_head", "d", "ctx", "vocab")}


if __name__ == "__main__":
    main()
