"""Vocabulary and training sequences from the files of `make lm-data`."""
import random
from collections import defaultdict
from dataclasses import dataclass

import torch

from sjtl import BOS, PAD, UNK

# First token of a sequence: `<bos>` before Han-Lo text (tsbp), `<han>` before text written in Hanji only (iCorpus), so the news
# text teaches words without teaching that ê is written 的. The older collections each have their own for the same reason: their
# authors romanize other words than tsbp's.
SCORED = {"tsbp": "<bos>", "icorpus": "<han>"}
PROSE = [
    "ungian_guliau_supin", "nmtl_dadwt", "khinhoan_pojbh", "kipsupin_2009", "tgb_tongsin", "taigi_bible_nt", "kok4hau7",
]
FIRST = SCORED | {source: f"<{source}>" for source in PROSE}


@dataclass
class Article:
    source: str
    ids: list  # units, boundaries included


class Vocab:
    def __init__(self, tokens):
        self.tokens = tokens
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.sep = self.ids["<sep>"]

    def encode(self, units):
        return [self.ids.get(u, UNK) for u in units.split()]


def read_readings(path):
    """[(character, syllable, frequency)]"""
    with open(path, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    return [(c, s, int(n)) for c, s, n in rows]


def read_syllables(path):
    with open(path, encoding="utf-8") as f:
        return f.read().split()


def extend_vocab(base, readings, syllables):
    """The pretrained tokens, then `<han>`, `<roman>`, the dictionary's characters they lack, its toned syllables, and the first
    tokens of the older collections."""
    known = set(base)
    characters = sorted({c for c, _, _ in readings} - known)
    return Vocab([*base, "<han>", "<roman>", *characters, *sorted(syllables), *(FIRST[s] for s in PROSE)])


def new_rows(vocab, base_emb, readings):
    """Embedding rows of the tokens past `base_emb`: a syllable starts as the frequency-weighted mean of the characters read so
    (toned; toneless when no character has that tone), a character as the mean of the characters sharing its readings, a first token
    as `<bos>`. What has no such character starts as the mean of the rest."""
    n = len(base_emb)
    toned, toneless, of_character = defaultdict(list), defaultdict(list), defaultdict(list)
    for character, syllable, frequency in readings:
        of_character[character].append((syllable, frequency))
        row = vocab.ids[character]
        if row < n:
            toned[syllable].append((row, frequency))
            toneless[syllable.rstrip("123456789")].append((row, frequency))

    def mean(pairs):
        rows, weights = zip(*pairs)
        w = torch.tensor(weights, dtype=torch.float32)
        return (base_emb[list(rows)] * (w / w.sum())[:, None]).sum(0)

    def start(token):
        if token in FIRST.values():
            return base_emb[BOS]
        if token in of_character:
            shared = [(row, f * g) for s, f in of_character[token] for row, g in toned[s]]
            return mean(shared) if shared else None
        pairs = toned.get(token) or toneless.get(token.rstrip("123456789"))
        return mean(pairs) if pairs else None

    rows = [start(t) for t in vocab.tokens[n:]]
    rest = torch.stack([r for r in rows if r is not None]).mean(0)
    missing = [t for t, r in zip(vocab.tokens[n:], rows) if r is None]
    return torch.stack([rest if r is None else r for r in rows]), missing


def read_articles(path, vocab):
    with open(path, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    unknown = {source for source, _, _ in rows} - set(FIRST)
    if unknown:
        raise ValueError(f"{path}: no first token for {sorted(unknown)}")
    return [Article(source, vocab.encode(units)) for source, _, units in rows]


def cut(article, vocab, ctx, rng):
    """Sequences of whole clauses covering the article once: one clause in three alone, the others packed up to a random length.
    Every clause keeps the boundary after it, so the model learns where text ends. A clause over the context is cut with one token
    of overlap (BopoMola `docs/training.md` §7.2). `ctx` positions read `ctx` tokens and predict the one after."""
    clauses, clause = [], []
    for i in article.ids:
        clause.append(i)
        if i == vocab.sep:
            clauses.append(clause)
            clause = []
    if clause:
        clauses.append([*clause, vocab.sep])

    first = vocab.ids[FIRST[article.source]]
    at = 0
    while at < len(clauses):
        limit = 0 if rng.random() < 1 / 3 else rng.randint(16, ctx)
        body = list(clauses[at])
        at += 1
        while at < len(clauses) and len(body) + len(clauses[at]) <= limit:
            body += clauses[at]
            at += 1
        yield [first, *body[:ctx]]
        for i in range(ctx, len(body), ctx):
            # The overlap token stands where the first token does: it is context, not scored again.
            yield [body[i - 1], *body[i : i + ctx]]


def sequences(articles, vocab, ctx, seed):
    rng = random.Random(seed)
    return [s for a in articles for s in cut(a, vocab, ctx, rng)]


def batches(seqs, tokens, seed=None):
    """(n, t + 1) id tensors of about `tokens` tokens, sequences of similar length together; widths are multiples of 8 so the GPU
    sees few shapes. Shuffled when a seed is given."""
    order = list(range(len(seqs)))
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(order)
    order.sort(key=lambda i: len(seqs[i]))
    out, batch, width = [], [], 0
    for i in order:
        w = -(-(len(seqs[i]) - 1) // 8) * 8
        if batch and (w != width or w * (len(batch) + 1) > tokens):
            out.append(batch)
            batch = []
        batch.append(i)
        width = w
    out.append(batch)
    if seed is not None:
        rng.shuffle(out)
    for batch in out:
        width = -(-max(len(seqs[i]) - 1 for i in batch) // 8) * 8 + 1
        ids = torch.full((len(batch), width), PAD)
        for row, i in enumerate(batch):
            ids[row, : len(seqs[i])] = torch.tensor(seqs[i])
        yield ids
