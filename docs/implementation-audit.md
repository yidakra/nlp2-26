# Track 2 Implementation Audit

**Scope:** correctness audit of the WMT25/26 Terminology Task **Track 2** (en↔zh, document-level legal/finance MT) evaluation, inference, and training code, against the vendored official scorer (`wmt25-terminology/ranking/metric_track2/`) and the source papers/reference implementations (sacrebleu, Unbabel/COMET, xCOMET, PEFT/TRL, LoRA, GRPO, APE).

**Verdict:** the string-similarity metrics are computed correctly, but several **results-affecting bugs** exist on the generation/training/quality-metric side. Fixes are implemented and tested on branch `fix/impl-audit` (commit `397085f`, 25 unit tests). Re-running the affected experiments is required to trust the corresponding results; that is deferred to the team's decision.

---

## 0. Critical context: two versions of the code

- **`origin/main` (HEAD `2d49151`)** — the merged, reviewed code (PRs #30–34). This is what the cluster re-score actually ran.
- **The local working tree** — had **uncommitted changes reverting all of those merged fixes** (150 insertions / 801 deletions across `eval.py`, `compute_track2_metrics.py`, `inference.py`, `train_term_aware_nmt.py`, `run_train_term_aware.slurm`): it deleted the zh BLEU tokenizer, the official `term_success_rate`, the XCOMET sentence aligner, and the APE `--draft-jsonl`/`ape` inference path. **Running the local code reproduces the old bugs.** These reverts were stashed (not committed); the fixes below build on clean HEAD.

Every finding below was **re-verified against HEAD** (what ran), not just the reverted tree.

---

## 1. Findings by severity

### CRITICAL

**C1 — XCOMET-XL is applied invalidly to document-level data.** `scripts/eval.py` split each document into sentences and (a) paired **every target sentence with the whole-document source** (XLM-R then truncated that source to 510 tokens and reused the wrong, oversized source for every sentence); (b) **dropped** omitted/inserted sentences via the alignment skip reward, so a failed or truncated translation was scored only on its few surviving sentences and received a near-normal score; (c) averaged only surviving pairs. → **All XCOMET numbers are untrustworthy** (biased upward exactly for the worst translations). *Fortunately the cluster XCOMET run had only reached 37/309 files — those are invalid anyway.*
**Fixed:** Gale-Church length alignment attaches each reference sentence's *true* source sentence; mt↔ref alignment is pivoted on the reference (one triple per ref sentence; omissions keep `mt=""` → scored low, i.e. penalized); system score = mean over **all** reference-sentence triples. Methodology in `docs/xcomet_methodology.md`. Tests: dropped-half MT scores strictly lower; scored source is a sentence not the whole doc; identical mt==ref ≈ 1.0.

**C2 — APE (RQ4) train/test leakage.** The paper (`paper/method_rq4_ape.tex`) specifies **two** direction-specific refiners with "no document seen at training is scored at test." The code trained **one** combined refiner (`prepare_ape_data.py::make_training` merged both directions; `submit_ape_pipeline.sh` trained one adapter for all 30 files). Because references are *parallel* (en+zh per doc) and the test set is year-partitioned by direction, the single refiner trained on an even-year en→zh example ingests the exact English text that is the **gold reference** when that year is scored zh→en. → **RQ4 results contaminated.**
**Fixed:** two direction-specific training files + two adapters, routed by direction; a test proves the disjointness the paper guarantees; added a triple-alignment guard.

**C3 — `term_coverage` reranking is a no-op.** List-valued glossary targets (`{"signs": ["跡象"]}`) were stringified to `"['跡象']"` (bracketed repr), which never substring-matches; every candidate scored 0 and `max(range(...))` always returned candidate 0. → The `strict:term_coverage:3` condition **never reranked** — it paid 3× decode and kept the first sample. Any "reranking improves terminology" claim is unsupported.
**Fixed:** list variants unwrapped so reranking actually selects; test confirms the term-containing candidate wins.

### HIGH

**H1 — SFT loss covered the entire prompt, not the target.** Both training scripts pre-rendered each example to one `"text"` string with no effective completion masking (and `packing=True`), so cross-entropy spanned instruction + full source doc + ~150-term list + target — the model was trained largely to reproduce the source and term list. **Fixed:** explicit label masking (prompt tokens → `-100`, target-only loss) via a completion collator; test asserts prompt/source/terminology labels are `-100`.

**H2 — SFT right-truncation silently dropped the target.** Whole documents + term lists exceed `max_length=4096`; right-truncation keeps the front, cutting the target (at the end). **Fixed:** overlong examples are dropped-and-counted (target never partially clipped); test covers it.

**H3 — `baseline` was not a terminology-free control.** `build_prompt` injected terminology for *all* strategies, so baseline vs strict differed only in wording and both injected terms on proper/random inputs. **Fixed (per team decision):** `baseline` now injects nothing (true no-term control); `strict` still injects. *Implication: baseline must be re-run to reflect this.*

### MEDIUM / LOW / disclosure

- **M1 — rerank/metric circularity.** The rerank objective is the same term-presence measure reported as TC; a TC gain from reranking is not independent evidence. Documented at the call site; read TC under `term_coverage` alongside XCOMET/BLEU/ChrF. (No redesign — that is a methods choice.)
- **M2 — naive `tc` column diverges from the official metric.** `compute_tc` is a binary coverage that differs from the official frequency-ratio `get_term_success_rate`. HEAD **also** computes `proper_term_acc`/`random_term_acc` via `term_success_rate`, which **is** faithful to the official scorer (frequency ratio + reference-validity gate + proper-dict-in-all-modes + substring). **Report `proper_term_acc`, not `tc`.**
- **L1 — GRPO reward ≈ terminology metric.** Not test leakage (uses only model generations + provided terms on training data), but it optimizes term coverage without a fluency term; disclose the circularity.
- **L2 — decoding is sampled, not greedy** (temp 0.7/top-p 0.8 even at 1 candidate), and outputs depend on `--batch-size` (seed folds in `batch_start`). Reproducible but not deterministic; note if the paper implies greedy.
- **L3 — training-corpus vs test overlap unverified.** CC-Aligned / HK-Legislation (train) vs HKMA reports (test) are different genres, but a dedup pass against `full_data_{year}` references is recommended before final runs.

### Confirmed CORRECT (the floor)
ChrF++ (`char_order=6, word_order=2`); BLEU with the `zh` tokenizer for Chinese targets (HEAD); `proper_term_acc`/`random_term_acc` (official-faithful); LoRA config (attention-only, r=16, α=2r); adapter save/load; output extraction (left-padding + prompt-slice, no echo/off-by-one); train/inference prompt parity.

---

## 2. Impact on the paper's results

| Result / RQ | Affected? | Why | Action |
|---|---|---|---|
| ChrF++ / BLEU / proper-term-acc | Correct **as computed** | Metrics are right (HEAD) | but they describe generations from buggy inference for the conditions below |
| **XCOMET quality comparisons** | **Invalid** | C1 corrupts all XCOMET scores | re-score with fixed XCOMET |
| **Reranking / strict:term_coverage** | **Invalid as "reranking"** | C3 — reranking never happened | re-generate with fixed rerank |
| baseline vs strict contrast | Confounded | H3 — baseline injected terms | re-generate baseline (now true control) |
| **APE (RQ4)** | **Contaminated** | C2 — cross-direction leakage | re-train 2 refiners + re-infer |
| Fine-tuning (LoRA/SFT) | Compromised objective | H1/H2 — loss on prompt + dropped targets | re-train adapters + re-infer |
| Model-size scaling (baseline ChrF/BLEU) | Directionally sound | string metrics correct | re-confirm after baseline re-run |

---

## 3. What a full re-run would entail (deferred to the team)

On `adeliev1` (≈377k SBU available — compute is not the constraint):
1. Regenerate **baseline** (true no-term) and **strict/term_coverage** (working rerank) for all models × 30 files.
2. Re-train **SFT LoRA** adapters (fixed masking/truncation) → re-infer.
3. Re-train **APE** (two direction-specific refiners) → re-infer.
4. Re-score everything with the **fixed XCOMET** + the already-correct ChrF++/BLEU/proper-term-acc.

## 4. Status of the interim re-score (context)
A recovery + re-score of 309 configs (99 regenerated baseline — 9B only 9/30 due to a since-replaced budget — + 210 recovered non-baseline) computed **correct** ChrF++/BLEU/proper-term-acc, but on **pre-fix generations**; XCOMET reached only 37/309 and used the **flawed** aligner. Treat those XCOMET numbers as void and the string metrics as provisional pending the re-runs above.

## 5. The fixes
Branch `fix/impl-audit` (commit `397085f`): `scripts/eval.py`, `scripts/data/prepare_ape_data.py`, `scripts/slurm/submit_ape_pipeline.sh`, `scripts/train_ape_refiner.py`, `scripts/train_term_aware_nmt.py`, `docs/xcomet_methodology.md`, `tests/` (25 passing). No push/PR yet.
