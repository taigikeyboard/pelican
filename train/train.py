"""Trains one language model (docs/roadmap.md phase 8).

    uv run --project train python train/train.py <run name> --base huiyi [--lora 16] [--lr 1e-4] ...
    uv run --project train python train/train.py <run name> --base none --layers 4 --width 256 ...
    uv run --project train python train/train.py <run name> --base <earlier run> --sources tsbp icorpus ...

Reads `make lm-data`'s files, writes `build/lm/runs/<run name>/`: `model.pt` (the weights with the lowest dev loss) and `log.json`
(arguments, data hashes, dev loss after every evaluation).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import data
import sjtl
from model import LM, Config

BUILD = Path(__file__).resolve().parent.parent / "build"
CTX = 64


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("--base", required=True, help="start from 會意 (huiyi), random weights (none) or an earlier run (its name)")
    p.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 trains every weight")
    p.add_argument("--layers", type=int, default=4, help="with --base none")
    p.add_argument("--width", type=int, default=256, help="with --base none")
    p.add_argument("--heads", type=int, default=4, help="with --base none")
    p.add_argument("--sources", nargs="+", choices=list(data.FIRST), default=list(data.FIRST))
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-new", type=float, default=1e-3, help="rate of the embedding rows added to 會意")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--decay", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3, help="evaluations without a lower dev loss before stopping")
    p.add_argument("--evals-per-epoch", type=int, default=2)
    p.add_argument("--batch", type=int, default=4096, help="tokens per step")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, help="stop after this many steps (smoke run)")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.lora and args.base != "huiyi":
        p.error("--lora needs --base huiyi")
    if args.base == args.name:
        p.error("a run cannot overwrite its own base")
    if not set(args.sources) & set(data.SCORED):
        p.error("--sources needs tsbp or icorpus: the dev loss comes from them")
    return args


def device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def build(args):
    """(model, vocabulary)"""
    readings = data.read_readings(BUILD / "lm/data/readings.tsv")
    syllables = data.read_syllables(BUILD / "lm/data/syllables.txt")
    config, tokens, tensors = sjtl.read(BUILD / "huiyi/tinylm.sjtl")
    vocab = data.extend_vocab(tokens, readings, syllables)
    n_new = len(vocab.tokens) - len(tokens)
    if args.base not in ("huiyi", "none"):
        saved = torch.load(BUILD / "lm/runs" / args.base / "model.pt", weights_only=True)
        if saved["tokens"] != vocab.tokens:
            sys.exit(f"{args.base} has another vocabulary")
        model = LM(Config(**saved["config"] | {"dropout": args.dropout}))
        model.load_tensors(saved["tensors"])
        return model, vocab
    if args.base == "none":
        return LM(Config(args.layers, args.heads, args.width, CTX, len(vocab.tokens), args.dropout)), vocab
    model = LM(Config(**config, vocab=len(vocab.tokens), dropout=args.dropout, lora=args.lora), n_new)
    rows, missing = data.new_rows(vocab, tensors["emb"], readings)
    print(f"{n_new} new tokens, {len(missing)} with no reading to start from")
    tensors["emb"] = torch.cat([tensors["emb"], rows])
    model.load_tensors(tensors)
    return model, vocab


def optimizer(model, args):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            key = (args.lr_new if name == "emb_new" else args.lr, args.decay if p.dim() == 2 else 0.0)
            groups.setdefault(key, []).append(p)
    groups = [{"params": ps, "lr": lr, "peak": lr, "weight_decay": decay} for (lr, decay), ps in groups.items()]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95))


@torch.no_grad()
def dev_loss(model, vocab, articles, on, selected):
    """Mean negative log-likelihood (nats) per token: by source, and of tsbp by token class."""
    model.eval()
    sums = {}
    syllables = torch.tensor([t[-1] in "123456789" and t[0].isascii() for t in vocab.tokens], device=on)
    for source in data.SCORED:
        seqs = data.sequences([a for a in articles if a.source == source], vocab, CTX, seed=0)
        for ids in data.batches(seqs, 4096):
            ids = ids.to(on)
            target = ids[:, 1:]
            nll = F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), target, reduction="none").float()
            sep, syllable = target == vocab.sep, syllables[target]
            for name, mask in (("sep", sep), ("syllable", syllable), ("han", (target != data.PAD) & ~sep & ~syllable)):
                total, count = sums.get((source, name), (0.0, 0))
                sums[source, name] = total + (nll * mask).sum().item(), count + int(mask.sum())
    model.train()
    if on == "mps":
        torch.mps.empty_cache()  # the evaluation's shapes would stay cached beside the training's

    def mean(*keys):
        return round(sum(sums[k][0] for k in keys) / sum(sums[k][1] for k in keys), 4)

    classes = ("han", "syllable", "sep")
    return (
        # What picks the checkpoint: the scored sources the run trains on.
        {"selected": mean(*((source, c) for source in data.SCORED if source in selected for c in classes))}
        | {source: mean(*((source, c) for c in classes)) for source in data.SCORED}
        | {f"tsbp-{c}": mean(("tsbp", c)) for c in classes}
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    args = arguments()
    torch.manual_seed(args.seed)
    on = device()
    out = BUILD / "lm/runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    model, vocab = build(args)
    model.to(on)
    files = {f: BUILD / "lm/data" / f for f in ("train.tsv", "dev.tsv", "readings.tsv", "syllables.txt")}
    train = [a for a in data.read_articles(files["train.tsv"], vocab) if a.source in args.sources]
    dev = data.read_articles(files["dev.tsv"], vocab)
    ids = [i for a in train for i in a.ids]
    print(f"{len(vocab.tokens)} tokens, {len(ids)} training tokens, {ids.count(data.UNK)} of them unknown")
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {trained:,} trained, on {on}")

    if args.base not in ("huiyi", "none"):
        files["base"] = BUILD / "lm/runs" / args.base / "model.pt"
    log = {
        "arguments": vars(args),
        "torch": torch.__version__,
        "sha256": {name: sha256(path) for name, path in files.items()} | {"huiyi": sjtl.HUIYI_SHA256},
        "trained_parameters": trained,
        "dev": [],
    }
    best = {"selected": math.inf}
    stale = step = 0
    start = time.time()

    def evaluate():
        nonlocal best, stale
        loss = dev_loss(model, vocab, dev, on, args.sources) | {"step": step, "seconds": round(time.time() - start)}
        log["dev"].append(loss)
        print(json.dumps(loss), flush=True)
        if not math.isfinite(loss["selected"]):
            sys.exit("the loss is not finite")
        if loss["selected"] < best["selected"]:
            best, stale = loss, 0
            config = model.c.asdict() | {"lora": 0, "dropout": 0.0}
            torch.save({"config": config, "tokens": vocab.tokens, "tensors": model.tensors()}, out / "model.pt")
        else:
            stale += 1
        (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")

    evaluate()  # the starting point: for 會意, what the new rows' initialization alone gives
    opt = optimizer(model, args)
    epoch_steps = sum(1 for _ in data.batches(data.sequences(train, vocab, CTX, seed=args.seed), args.batch))
    total = args.steps or args.epochs * epoch_steps
    every = max(1, epoch_steps // args.evals_per_epoch)
    print(f"{epoch_steps} steps per epoch, at most {total}")
    for epoch in range(args.epochs):
        # Cut anew every epoch, so a clause is seen in different contexts.
        seed = f"{args.seed}:{epoch}"
        for ids in data.batches(data.sequences(train, vocab, CTX, seed), args.batch, seed):
            rate = min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for group in opt.param_groups:
                group["lr"] = group["peak"] * rate
            ids = ids.to(on)
            loss = F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:], ignore_index=data.PAD)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.3f} {time.time() - start:.0f}s", flush=True)
            if step % every == 0 or step == total:
                evaluate()
            if step == total or stale >= args.patience:
                break
        if step == total or stale >= args.patience:
            break
    # Epochs differ by a few steps, so the last one can end before `total`.
    if log["dev"][-1]["step"] != step:
        evaluate()
    print(f"best dev loss {best['selected']} at step {best['step']}")


if __name__ == "__main__":
    main()
