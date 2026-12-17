# `hanlo.tslm`: licence and attribution

The weights in this directory are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), not under
the code's Apache-2.0. Whoever shares them, or weights trained further from
them, keeps this licence and this attribution.

## Adapted from 會意

`hanlo.tslm` is adapted from **會意 SJ-SR-10-31M** by Nanako0129 (BopoMola /
shanjie), CC BY-SA 4.0:
<https://github.com/Nanako0129/shanjie/releases/tag/sj-sr-10-31m>
(`tinylm.sjtl`, SHA-256
`ee109fb284cbd5fea8db825752fec5b8a08deb6541d772dc682091e2c99c70d4`).

Its release notes name the text it was trained on:

- Chinese Wikipedia, dump of 2026-10-01, first 200,000 articles: CC BY-SA
  4.0, Wikipedia contributors.
- Mozilla Common Voice, sentences in Traditional Chinese (Taiwan): CC0.
- Tatoeba, Chinese sentences: CC BY 2.0 FR, Tatoeba contributors.
- Synthetic colloquial Taiwanese Mandarin sentences, output of gpt-oss-120b.
- Public messages of g0v's Slack channel `#rand0m`: CC0.
- Articles and comments of public boards of a Taiwanese forum.
- OPUS OpenSubtitles v2018, Traditional Chinese: P. Lison and J. Tiedemann,
  2016, *OpenSubtitles2016: Extracting Large Parallel Corpora from Movie and
  TV Subtitles*, in Proceedings of the 10th International Conference on
  Language Resources and Evaluation (LREC 2016); subtitles from
  <http://www.opensubtitles.org/>.

## Changes

By the pelican project (formerly taigi-segmenter), 2026-12-17 (`train/`, docs/roadmap.md § 8):

- 7,918 tokens added to the vocabulary: toned Tâi-lô syllables, Taiwanese
  Hanji the base model lacks, and markers for romanized words and for the
  source of a text.
- All weights trained further on Taiwanese text, then rounded to int8 again
  and stored in another file format (`train/tslm.py`).

The Taiwanese text comes from
taigikeyboard/taigi-corpus, a private repository,
and belongs to its authors and editors; only weights are published here, not
the text:

- 台文通訊BONG報 (`tsbp`), <https://tsbp.tgb.org.tw>.
- iCorpus 臺華平行新聞語料庫, Han / Tâi-lô edition by 薛丞宏
  (`icorpus_hanji`): CC BY 4.0.
- 楊允言 et al., NSC Taiwanese text corpus, 2005 (`ungian_guliau_supin`).
- 國立臺灣文學館 台語文數位典藏資料庫 (`nmtl_dadwt`).
- 國立臺灣師範大學 台灣白話字文獻館 (`khinhoan_pojbh`).
- 教育部 character and word frequency survey texts, 2009 (`kipsupin_2009`).
- TGB 通訊 (`tgb_tongsin`).
- Three translations of the New Testament in Taiwanese (`taigi_bible_nt`).
- 國校仔課本 (`kok4hau7`).
