"""Compares trained models on the converter's own dev candidates (`make lm-data`): each sentence's cheapest candidates are ranked by
`cost - alpha * LL` and the winner scored.

    uv run --project train python train/rerank.py <run name> ... [--sentences 500] [--fp32]

Weights go through int8 and back first, as the shipped file will hold them. This is the re-ranking baseline of roadmap phase 8, not
the ship gate: phase 9 searches the lattice with the model instead of picking among finished candidates.

Every run after the first is also paired with the first, sentence by sentence. Alpha is the best of the grid on the very sentences
tested, so p only describes: it is no evidence for shipping.
"""
import argparse
import csv
import json
import math
from itertools import groupby

import torch
import torch.nn.functional as F

import data
from model import LM, Config, quantized
from train import BUILD, CTX, device, sha256

ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
RANKS = (8, 64)
FIRST = {"kautian": "<han>", "icorpus": "<han>", "tsbp": "<bos>"}


def read_candidates(path, limit):
    """[((set, form, id), [(cost, characters, errors, units)])], the first `limit` sentences of each set. A sentence with nothing
    to compare (an all-foreign line) is left out."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        out, seen = [], {}
        for key, group in groupby(rows, key=lambda r: (r["set"], r["form"], r["id"])):
            ids = seen.setdefault(key[0], set())
            if key[2] not in ids and len(ids) == limit:
                continue
            ids.add(key[2])
            candidates = [(float(r["cost"]), int(r["characters"]), int(r["errors"]), r["units"]) for r in group]
            if candidates[0][1]:
                out.append((key, candidates))
    return out


@torch.no_grad()
def log_likelihoods(model, vocab, texts, on):
    """{(first token, units): natural-log likelihood of the units and of the text ending there}. Text over the context is scored in
    pieces with one token of overlap."""
    owners, seqs = [], []
    for first, units in texts:
        ids = vocab.encode(units)
        if ids[-1:] != [vocab.sep]:
            ids.append(vocab.sep)
        ids = [vocab.ids[first], *ids]
        for at in range(0, len(ids) - 1, CTX):
            owners.append((first, units))
            seqs.append(ids[at : at + CTX + 1])
    out = dict.fromkeys(texts, 0.0)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    at = 0
    # `batches` sorts by length the same stable way, so rows come back in this order.
    for ids in data.batches(seqs, 8192):
        ids = ids.to(on)
        target = ids[:, 1:]
        nll = F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), target, ignore_index=data.PAD, reduction="none")
        for total in nll.sum(1).tolist():
            out[owners[order[at]]] -= total
            at += 1
    return out


def mcnemar(fixes, breaks):
    """Exact two-sided p."""
    n, k = fixes + breaks, min(fixes, breaks)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def pick(candidates, scores, rank, alpha):
    """(characters, errors) of the winner; the first of equals, so `alpha` 0 is the converter's own choice."""
    best = min(range(min(rank, len(candidates))), key=lambda i: candidates[i][0] - alpha * scores[i])
    return candidates[best][1:3]


def paired(base, new):
    fixes = sum(n and not b for b, n in zip(base, new))
    breaks = sum(b and not n for b, n in zip(base, new))
    return {"fixes": fixes, "breaks": breaks, "p": float(f"{mcnemar(fixes, breaks):.2g}")}


def report(sentences, scores):
    """Per rank: one alpha for every set and form (the highest mean sentence accuracy), and the results there. Also whether each
    sentence is exact there: {(rank, set and form): [bool]}."""
    groups = {}
    for (key, candidates), s in zip(sentences, scores):
        groups.setdefault(key[:2], []).append((candidates, s))

    def accuracy(group, rank, alpha):
        picks = [pick(c, s, rank, alpha) for c, s in group]
        return [errors == 0 for _, errors in picks], 1 - sum(e for _, e in picks) / sum(n for n, _ in picks)

    out, hits = {}, {}
    for rank in RANKS:
        table = {a: {k: accuracy(g, rank, a) for k, g in groups.items()} for a in ALPHAS}
        mean = {a: sum(sum(exact) / len(exact) for exact, _ in t.values()) / len(t) for a, t in table.items()}
        alpha = max(ALPHAS, key=mean.get)
        rows = {}
        for k, (exact, characters) in table[alpha].items():
            base, base_characters = table[0.0][k]
            hits[rank, " ".join(k)] = exact
            rows[" ".join(k)] = {
                "sentences": len(exact),
                "exact": [round(100 * sum(base) / len(base), 1), round(100 * sum(exact) / len(exact), 1)],
                "characters": [round(100 * base_characters, 1), round(100 * characters, 1)],
            } | paired(base, exact)
        out[rank] = {"alpha": alpha, "mean exact by alpha": {a: round(100 * m, 2) for a, m in mean.items()}, "sets": rows}
    return out, hits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--sentences", type=int, default=500, help="per set; the file holds 2,000")
    p.add_argument("--fp32", action="store_true", help="score the weights as trained")
    args = p.parse_args()
    on = device()
    path = BUILD / "lm/data/candidates.tsv"
    measured = {"sentences": args.sentences, "fp32": args.fp32, "candidates.tsv": sha256(path)}
    sentences = read_candidates(path, args.sentences)
    texts = list(dict.fromkeys((FIRST[key[0]], c[3]) for key, cs in sentences for c in cs))
    first = None
    for run in args.runs:
        saved = torch.load(BUILD / "lm/runs" / run / "model.pt", weights_only=True)
        model = LM(Config(**saved["config"]))
        model.load_tensors(saved["tensors"] if args.fp32 else quantized(saved["tensors"]))
        model.to(on).eval()
        ll = log_likelihoods(model, data.Vocab(saved["tokens"]), texts, on)
        result, hits = report(sentences, [[ll[FIRST[key[0]], c[3]] for c in cs] for key, cs in sentences])
        first = first or hits
        against = {f"best of {rank}, {name}": paired(first[rank, name], exact) for (rank, name), exact in hits.items()}
        log = measured | {"best of": result, "against": {args.runs[0]: against}}
        (BUILD / "lm/runs" / run / "rerank.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
        for rank, r in result.items():
            print(f"{run}, best of {rank}, alpha {r['alpha']}  {r['mean exact by alpha']}")
            for name, row in r["sets"].items():
                (b, e), (bc, c) = row["exact"], row["characters"]
                print(f"  {name:<20} exact {b:5.1f} -> {e:5.1f}   characters {bc:5.1f} -> {c:5.1f}   "
                      f"fixes {row['fixes']:>4} breaks {row['breaks']:>3} p {row['p']}")
        if run != args.runs[0]:
            for name, d in against.items():
                print(f"  against {args.runs[0]}, {name:<32} fixes {d['fixes']:>4} breaks {d['breaks']:>3} p {d['p']}")


if __name__ == "__main__":
    main()
