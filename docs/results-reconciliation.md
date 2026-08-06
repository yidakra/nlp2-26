# Track 2 Results: Paper vs. Corrected Code

Reconciliation of the WMT26 paper's Track 2 numbers (`yidakra/terminology_translation_latest`, `report/report.tex`) against a full re-run with the corrected implementation (`yidakra/nlp2-26` PR #35). Companion to [`implementation-audit.md`](implementation-audit.md).

**TL;DR:** the re-run faithfully reproduces the paper on the metrics that were correct (ChrF++, zh→en BLEU), which validates the setup — so the differences below are attributable to the *fixes*, not to re-run drift. The material corrections are: **(1) every en→zh BLEU in the paper is understated ~8–10×** (wrong tokenizer), **(2) XCOMET is now reliable** (was caveated as unreliable), and **(3) the strict-vs-baseline comparison needs reframing** (it was confounded by a rerank no-op and a term-injecting "baseline").

---

## 1. Validation: the re-run reproduces the paper
Noterm-baseline is directly comparable (both are genuinely term-free). ChrF++ and zh→en BLEU match within generation noise:

| Model | ChrF++ paper / mine | zh→en BLEU paper / mine |
|---|---|---|
| Qwen3.5-2B | 26.5 / 26.1 | 26.7 / 26.5 |
| Qwen3.5-9B | 36.2 / 36.1 | 37.0 / 36.9 |
| gemma-4-E2B | 30.6 / 30.4 | 30.8 / 30.8 |
| gemma-4-E4B | 31.9 / 32.8 | 32.3 / 32.7 |

## 2. CRITICAL: en→zh BLEU is understated ~8–10× in the paper
The paper computes BLEU with sacrebleu's default `13a` tokenizer, which does not segment Chinese — for a Chinese target this is degenerate (near-zero n-gram matches). The official WMT25 Track 2 scorer uses `tokenize="zh"` for Chinese targets. Corrected (noterm baseline, en→zh):

| Model | en→zh BLEU **paper** | en→zh BLEU **corrected (zh tok)** |
|---|--:|--:|
| Qwen3.5-2B | 3.3 | **30.6** |
| Qwen3.5-9B | 5.3 | **46.1** |
| gemma-4-E2B | 5.2 | **37.0** |
| gemma-4-E4B | 5.6 | **40.3** |

This affects **every en→zh BLEU cell** in Table 2 and in the adapter (Table 3), GRPO (Table 4), and APE (Table 7) tables. zh→en BLEU is unaffected (English target → `13a` is correct).

## 3. XCOMET is now reliable (upgrade from "secondary/unreliable")
The paper caveats XCOMET-XL as "unreliable due to encoder truncation… secondary signal." The bug was threefold: each target sentence was paired with the *whole-document* source (truncated to 510 tokens and reused), omitted sentences were dropped (inflating failed translations), and scores averaged only surviving pairs. The corrected version (Gale-Church src↔ref alignment + reference-pivoted mt↔ref alignment + omission penalty, validated on GPU) produces clean, monotonic, trustworthy scores and can be a **primary** metric:

| | 0.8B | 2B | 4B | 9B |
|---|--:|--:|--:|--:|
| baseline | 0.582 | 0.664 | 0.732 | 0.746 |
| strict | 0.601 | 0.678 | 0.740 | 0.759 |

(strict > baseline on every model; clean model scaling.)

## 4. Reframing needed: "strict shows no consistent advantage"
The paper concludes strict reranking gives mixed/negligible gains. That conclusion is confounded by two bugs:
- **`term_coverage` reranking was a no-op** — list-valued glossary targets were stringified to `"['x']"`, never matched, so `max()` always returned candidate 0. The `strict:k=0` runs paid 3× decode but never reranked.
- **"baseline" secretly injected terminology** (the prompt added the glossary for all strategies), so paper-baseline vs paper-strict was "terms+wording" vs "terms+wording+broken-rerank" ≈ equal.

In the corrected run, **baseline is a true no-term control**, so corrected "strict > baseline everywhere" measures **term-injection helping** (consistent with the paper's own noterm→proper gap), *not* whether the fixed reranking helps. **To isolate the fixed reranking's effect, a "terms-injected, no-rerank" (num_candidates=1) condition is needed** — planned.

## 5. Term metric
The paper's **TC** is a naive binary source-filtered coverage that diverges from the official WMT25 `get_term_success_rate` (frequency ratio + reference-validity gate + proper-dict-in-all-modes). The corrected run reports the official-faithful `proper_term_acc` alongside; report that for leaderboard comparability.

## 6. Still buggy → tables not yet trustworthy (re-run pending)
RQ3 (SFT / GRPO, Tables 3–4) and RQ4 (size-ablation figure, APE Table 7) rely on the **SFT prompt-masking bug** (loss over the whole prompt), **target truncation**, and the **APE cross-direction leakage** (single combined refiner ingesting parallel references) — all fixed in PR #35 but requiring re-training + re-inference before those tables are trustworthy.

## Corrected core-RQ table (all 4 metrics, avg over 30 files/model)
| Model | | ChrF++ | BLEU | Term-Acc | XCOMET |
|---|---|--:|--:|--:|--:|
| Qwen3.5-0.8B | baseline / strict | 30.8 / 38.3 | 19.2 / 22.9 | 19.1 / 44.4 | 0.582 / 0.601 |
| Qwen3.5-2B | baseline / strict | 44.4 / 46.3 | 28.6 / 32.4 | 29.8 / 49.6 | 0.664 / 0.678 |
| Qwen3.5-4B | baseline / strict | 50.7 / 53.0 | 37.8 / 39.9 | 43.4 / 61.6 | 0.732 / 0.740 |
| Qwen3.5-9B | baseline / strict | 53.3 / 55.7 | 41.5 / 44.8 | 49.6 / 65.4 | 0.746 / 0.759 |
| gemma-4-E2B | baseline / strict | 48.6 / 50.7 | 33.9 / 36.7 | 39.5 / 55.7 | 0.716 / 0.728 |
| gemma-4-E4B | baseline / strict | 50.4 / 52.5 | 36.5 / 40.3 | 44.3 / 62.6 | 0.737 / 0.752 |

(BLEU here averages both directions; the en→zh half is the corrected `zh`-tokenizer value.)
