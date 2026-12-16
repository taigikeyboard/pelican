"""The parts whose silent failure a training run would not show."""
import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import rerank  # noqa: E402
import sjtl  # noqa: E402
from model import LM, Config  # noqa: E402

HUIYI = ROOT.parent / "build/huiyi/tinylm.sjtl"
BASE = ["<pad>", "<unk>", "<bos>", "食", "個", "的", "<sep>"]


@pytest.mark.skipif(not HUIYI.exists(), reason="make huiyi")
def test_the_stock_model_scores_as_the_numpy_reference():
    config, tokens, tensors = sjtl.read(HUIYI)
    model = LM(Config(**config, vocab=len(tokens))).eval()
    model.load_tensors(tensors)
    ids = {t: i for i, t in enumerate(tokens)}
    fixture = json.loads((ROOT.parent / "crates/tinylm/tests/parity.json").read_text())
    worst = 0.0
    for group in fixture["groups"]:
        for candidate, expected in zip(group["cands"], group["ll"]):
            if not candidate:
                continue
            text = [sjtl.BOS, *(ids.get(c, sjtl.UNK) for c in group["context"] + candidate)]
            with torch.no_grad():
                lp = model(torch.tensor([text[:-1]])).double().log_softmax(-1)[0]
            start = len(group["context"])
            ll = sum(lp[i, text[i + 1]].item() for i in range(start, len(text) - 1)) / torch.log(torch.tensor(10.0)).item()
            worst = max(worst, abs(ll - expected))
    assert worst < 1e-4


def test_new_rows_start_from_characters_of_the_same_reading():
    readings = [("食", "tsiah8", 3), ("個", "e5", 1), ("的", "e5", 3), ("个", "e5", 9)]
    vocab = data.extend_vocab(BASE, readings, ["e5", "e7", "tsiah8", "xyz1"])
    emb = torch.arange(14.0).reshape(7, 2)
    rows, missing = data.new_rows(vocab, emb, readings)
    row = {t: rows[i - 7].tolist() for t, i in vocab.ids.items() if i >= 7}
    assert row["<han>"] == emb[2].tolist()
    assert row["tsiah8"] == emb[3].tolist()
    # trace: 個 (8, 9) once, 的 (10, 11) three times; 个 has no pretrained row, so it adds nothing and starts from the two.
    assert row["e5"] == pytest.approx([9.5, 10.5])
    assert row["个"] == pytest.approx([9.5, 10.5])
    assert row["e7"] == pytest.approx([9.5, 10.5])  # no character read e7: toneless
    assert missing == ["<roman>", "xyz1"]


def test_sequences_score_every_unit_once():
    vocab = data.Vocab([*BASE, "<han>", "<roman>"])
    rng = random.Random(1)
    units = [3 + rng.randrange(3) if rng.random() < 0.9 else vocab.sep for _ in range(2000)] + [3] * 200
    for source, first in (("tsbp", "<bos>"), ("icorpus", "<han>")):
        seqs = data.sequences([data.Article(source, units)], vocab, 64, seed=3)
        assert [i for s in seqs for i in s[1:]] == [*units, vocab.sep]
        assert max(map(len, seqs)) == 65
        assert seqs[0][0] == vocab.ids[first]


def test_batches_hold_every_sequence_once_in_length_order():
    seqs = [[2] + [3] * (1 + i * 7 % 64) for i in range(300)]
    rows = [[i for i in r if i != data.PAD] for b in data.batches(seqs, 512) for r in b.tolist()]
    assert rows == sorted(seqs, key=len)
    shuffled = [[i for i in r if i != data.PAD] for b in data.batches(seqs, 512, seed=1) for r in b.tolist()]
    assert sorted(shuffled) == sorted(seqs)


def test_lora_starts_as_the_base_and_merges():
    torch.manual_seed(0)
    c = Config(2, 2, 8, 16, 20)
    base = LM(c, 4).eval()
    tuned = LM(Config(2, 2, 8, 16, 20, lora=2), 4).eval()
    tuned.load_tensors(base.tensors())
    ids = torch.randint(3, 20, (3, 16))
    assert torch.allclose(tuned(ids), base(ids), atol=1e-6)
    with torch.no_grad():
        for layer in tuned.layers:
            layer.qkv.lora_b.normal_()
    merged = LM(c, 4).eval()
    merged.load_tensors(tuned.tensors())
    assert torch.allclose(merged(ids), tuned(ids), atol=1e-5)
    assert not torch.allclose(merged(ids), base(ids), atol=1e-2)


def test_likelihoods_belong_to_their_texts():
    torch.manual_seed(0)
    vocab = data.Vocab([*BASE, "<han>", "<roman>"])
    model = LM(Config(1, 2, 8, 64, len(vocab.tokens))).eval()
    texts = [("<bos>", "食 的"), ("<han>", "食 的"), ("<bos>", "食"), ("<bos>", " ".join(["食"] * 100))]
    together = rerank.log_likelihoods(model, vocab, texts, "cpu")
    for text in texts:
        assert together[text] == pytest.approx(rerank.log_likelihoods(model, vocab, [text], "cpu")[text], rel=1e-4)
    assert len(set(together.values())) == 4


def test_alpha_zero_is_the_converters_choice():
    candidates = [(1.0, 4, 2, "a"), (1.0, 4, 0, "b"), (3.0, 4, 1, "c")]
    assert rerank.pick(candidates, [-9.0, -5.0, -1.0], 8, 0.0) == (4, 2)
    # trace: 1 + 9 = 10, 1 + 5 = 6, 3 + 1 = 4.
    assert rerank.pick(candidates, [-9.0, -5.0, -1.0], 8, 1.0) == (4, 1)
    assert rerank.pick(candidates, [-9.0, -5.0, -1.0], 2, 1.0) == (4, 0)
