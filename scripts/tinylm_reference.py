"""Log-likelihoods of the parity fixture from BopoMola's numpy reference.

    python3 -I scripts/tinylm_reference.py <BopoMola checkout> build/huiyi/tinylm.sjtl \
        crates/tinylm/tests/parity.json

Reads the SJTL file with BopoMola's `export_sjtl.read_sjtl` (int8 restored as
q * scale), runs `tinylm.NumpyLM` in float64 and scores every candidate with
`tinylm.ll_many` (log10, input [BOS] + context + candidate). The Rust crate
`tinylm` must reproduce these numbers (crates/tinylm/tests/parity.rs).
Needs numpy.
"""
import json
import os
import sys
import tempfile

# Contexts with competing candidates: Taigi Hanji (word and script choice),
# Mandarin, Latin letters and characters outside the vocabulary (UNK), and
# lengths up to the 64-token context.
GROUPS = [
    ("", ["我欲去台北", "我欲去臺北", "阮欲去台北", "我欲去 Tâi-pak"]),
    ("我明仔載", ["欲去學校", "會去學校", "个去學校", "的去學校"]),
    ("伊是我", ["的朋友", "个朋友", "會朋友", "ê 朋友"]),
    ("今仔日天氣", ["真好", "誠好", "足好", "真讚", "好"]),
    ("台灣人講台語，", ["這是阮的母語。", "這是阮兜的話。", "abc", "囥咧桌頂"]),
    ("", ["今天天氣很好，我們一起去公園散步吧。"]),
    ("在數位時代裡，語言的保存與傳承", ["變得更加重要", "越來越困難", "是一個挑戰"]),
    ("咱", [""]),
    ("", ["一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十一二"]),
    ("一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十一二三四五六七八九十", ["百千萬億", "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午"]),
]


def main(bopomola, sjtl, out):
    sys.path.insert(0, os.path.join(bopomola, "tools", "lib"))
    import numpy as np  # noqa: F401
    import tinylm
    from export_sjtl import read_sjtl

    head, chars, params = read_sjtl(sjtl)
    extra = ["[SEP]"] if head["boundary_k"] is not None else None
    with tempfile.TemporaryDirectory() as tmp:
        npz = os.path.join(tmp, "m.npz")
        tinylm.save_params(npz, params, chars, head["n_layer"], head["n_head"], head["ctx"], extra)
        model = tinylm.NumpyLM(npz)
    groups = []
    for context, cands in GROUPS:
        lls = tinylm.ll_many(model, [(context, c) for c in cands])
        groups.append({"context": context, "cands": cands, "ll": [float(x) for x in lls]})
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"sjtl_sha256_prefix": "ee109fb2", "groups": groups}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {out}: {sum(len(g['cands']) for g in groups)} candidates")


if __name__ == "__main__":
    main(*sys.argv[1:4])
