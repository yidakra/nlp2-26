# XCOMET scoring methodology (document-level Track 2)

XCOMET is a reference-based, source-aware metric whose XLM-R encoder truncates
each `(src, mt, ref)` input to 512 tokens, so whole documents cannot be scored
directly. `Evaluator.evaluate` (`scripts/eval.py`) therefore decomposes every
document into **genuinely parallel sentence triples, one per reference
sentence**, and scores those:

- **src ↔ ref** are aligned by an order-preserving Gale & Church style length
  model (`_align_src_to_ref`). Because the source and reference are faithful
  parallel human translations, sentence order is preserved, so each reference
  sentence is attached to its *true* source sentence — never the truncated,
  reused whole-document source. A reference sentence with no aligned source
  counterpart (a rare insertion) borrows the nearest aligned source span, so it
  stays sentence-sized rather than falling back to the whole document.
- **mt ↔ ref** are aligned by content similarity, pivoted on the reference
  (`_align_mt_to_ref`): exactly one entry per reference sentence. A reference
  sentence the MT omits keeps an empty hypothesis (`mt=""`), which XCOMET scores
  low, so **omissions are penalised, not dropped**.
- The **system score is the mean over all reference-sentence triples**, so
  partial or failed translations can no longer inflate their score by surviving
  on a few matched sentences.

Setting `sentence_level=False` falls back to scoring the single
`{src_doc, mt_doc, ref_doc}` triple; this is parallel but the encoder truncates
inputs beyond 512 tokens, dropping the document tail.
