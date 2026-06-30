#!/usr/bin/env python3
"""
Post-process Track 2 inference outputs:
  1. Map output files to input files via WandB metadata.json
  2. Enrich with references from reference files
  3. Compute ChrF++, BLEU, term coverage
  4. Write outputs/enriched/track2/*.jsonl and outputs/metrics/track2_quality_metrics.csv

Enriched filenames include the model slug so multiple models can coexist:
  {year}.{pair}.{mode}.{strategy}.{model_slug}.jsonl
"""

import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, cast

import sacrebleu

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
WANDB_DIR = REPO_ROOT / "wandb"
REF_DIR = REPO_ROOT / "wmt25-terminology" / "ranking" / "references" / "track2"
ENRICHED_DIR = REPO_ROOT / "outputs" / "enriched" / "track2"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"

PAIR_SRC = {"enzh": "en", "zhen": "zh"}
PAIR_TGT = {"enzh": "zh", "zhen": "en"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_src(s: str) -> str:
    """Normalize a source string for exact reference matching.

    Collapses all runs of whitespace to single spaces so trivial formatting
    differences between the inference input and the reference do not break the
    match, while keeping the *full* text as the key (no truncation) so two
    documents that share a boilerplate opening cannot collide.
    """
    return " ".join(s.split())


# Generic adapter directory names that do not, on their own, identify a run.
_GENERIC_ADAPTER_NAMES = {
    "final", "best", "last", "adapter", "output", "outputs", "checkpoint",
}


def _adapter_slug(adapter: str) -> str:
    """Build a stable, collision-resistant slug from an adapter path.

    Uses the directory basename, but when the basename is a generic checkpoint
    name (e.g. ``checkpoint-best``, ``final``) it prepends the parent directory
    so two different runs do not collapse to the same label and overwrite each
    other's enriched files / CSV rows.
    """
    p = Path(adapter)
    name = p.name
    is_generic = name.lower() in _GENERIC_ADAPTER_NAMES or name.lower().startswith("checkpoint")
    if is_generic and p.parent.name:
        return f"{p.parent.name}-{name}"
    return name


def parse_wandb_args(args: list[str]) -> dict[str, object]:
    d: dict[str, object] = {}
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--"):
            key = arg[2:].replace("-", "_")
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                d[key] = args[i + 1]
                i += 2
            else:
                d[key] = True
                i += 1
        else:
            i += 1
    return d


def _job_id_from_path(output_jsonl: str) -> int:
    """Extract SLURM job ID from output filename for recency comparison."""
    stem = Path(output_jsonl).stem  # e.g. "enzh_22181042_20260423_..."
    parts = stem.split("_")
    for part in parts:
        if part.isdigit() and len(part) >= 7:
            return int(part)
    return 0


def scan_wandb_runs() -> dict[str, dict[str, str]]:
    """Return mapping: output_jsonl_rel_path -> {input_jsonl, prompt_strategy, rerank_strategy, model_id}.

    When multiple runs share the same logical configuration (same input, strategy,
    and model), only the most recent one (highest SLURM job ID) is kept.
    """
    # key -> (job_id, output_jsonl, meta_dict)
    best: dict[tuple[str, str, str, str], tuple[int, str, dict[str, str]]] = {}

    for meta_file in sorted(WANDB_DIR.glob("run-*/files/wandb-metadata.json")):
        try:
            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)
            d = parse_wandb_args(meta.get("args", []))
            input_jsonl = d.get("input_jsonl")
            output_jsonl = d.get("output_jsonl")
            if not input_jsonl or not output_jsonl:
                continue
            if "track2" not in str(input_jsonl):
                continue
            try:
                if int(str(d.get("max_new_tokens", 0))) < 4096:
                    continue
            except (ValueError, TypeError):
                continue
            enable_thinking = str(d.get("enable_thinking", "False")).lower() in ("true", "1")
            prompt_strategy = str(d.get("prompt_strategy", "baseline"))
            effective_strategy = f"{prompt_strategy}_thinking" if enable_thinking else prompt_strategy
            adapter = str(d["adapter"]) if d.get("adapter") else ""
            meta_dict = {
                "input_jsonl": str(input_jsonl),
                "prompt_strategy": effective_strategy,
                "rerank_strategy": str(d.get("rerank_strategy", "none")),
                "model_id": str(d.get("model_id", "google/gemma-4-E2B-it")),
                "adapter": adapter,
            }
            config_key = (
                meta_dict["input_jsonl"],
                meta_dict["prompt_strategy"],
                meta_dict["rerank_strategy"],
                meta_dict["model_id"],
                meta_dict["adapter"],
            )
            job_id = _job_id_from_path(str(output_jsonl))
            if config_key not in best or job_id > best[config_key][0]:
                best[config_key] = (job_id, str(output_jsonl), meta_dict)
        except Exception:
            logger.exception("Failed to parse WandB metadata for %s", meta_file)
            continue

    return {output_jsonl: meta_dict for _, output_jsonl, meta_dict in best.values()}


def filter_terms_by_source(terms: dict[str, Any], src: str) -> dict[str, Any]:
    """Keep only terms whose source side appears in the source text."""
    src_lower = src.lower()
    filtered = {k: v for k, v in terms.items() if str(k).lower() in src_lower}
    return filtered if filtered else terms


def compute_tc(
    mt_texts: list[str],
    term_dicts: list[dict[str, Any]],
    src_texts: list[str] | None = None,
) -> float | None:
    """Compute naive term coverage.

    If src_texts is provided, TC is computed over terms that appear in the
    source text (matching inference-time filtering). Otherwise all glossary
    terms are used as the denominator.
    """
    total = 0
    covered = 0
    for idx, (mt, terms) in enumerate(zip(mt_texts, term_dicts)):
        if not terms:
            continue
        if src_texts is not None:
            terms = filter_terms_by_source(terms, src_texts[idx])
            if not terms:
                continue
        mt_lower = mt.lower()
        for tgt_val in terms.values():
            targets: list[str] = [str(x) for x in cast(list[object], tgt_val)] if isinstance(tgt_val, list) else [str(tgt_val)]
            for target in targets:
                target_lower = target.lower().strip()
                if not target_lower:
                    continue
                total += 1
                if target_lower.isascii() and any(c.isalnum() or c == "_" for c in target_lower):
                    pattern = re.compile(
                        r"(?<![A-Za-z0-9_])" + re.escape(target_lower) + r"(?![A-Za-z0-9_])",
                        re.IGNORECASE,
                    )
                    covered += bool(pattern.search(mt))
                else:
                    covered += target_lower in mt_lower
    return (covered / total) if total > 0 else None


def term_success_rate(
    srcs: list[str],
    hyps: list[str],
    refs: list[str],
    term_dicts: list[dict[str, Any]],
    lowercase: bool = True,
) -> float | None:
    """Official WMT25 Track 2 term success rate.

    Faithful reimplementation of
    ``wmt25-terminology/ranking/metric_track2/evaluate_track2.py`` so internal
    numbers are directly comparable to the leaderboard. Differs from the naive
    ``compute_tc`` above in three ways that all matter for comparability:

      1. Denominator unit is the *source-term key*, not each target alternative;
         alternatives are pooled (OR) in the numerator.
      2. A term is only counted when its source side appears in the source AND
         *any* target alternative appears in the *reference* (the official
         "GPT-extracted, human-reviewed mapping" gate).
      3. Per-term score is the count ratio ``min(Σ_t hyp.count(t) /
         src.count(src_term), 1.0)``, macro-averaged over valid keys. Matching
         is plain substring (``str.count``), lowercased, like the official.

    Returns None if no valid terms were found across all documents.
    """
    valid_terms = 0.0
    aggregated = 0.0
    for src, hyp, ref, term_dict in zip(srcs, hyps, refs, term_dicts):
        if not term_dict:
            continue
        s_src = src.lower() if lowercase else src
        s_hyp = hyp.lower() if lowercase else hyp
        s_ref = ref.lower() if lowercase else ref
        for src_term, trg_terms in term_dict.items():
            src_term = str(src_term).strip()
            if not src_term:
                continue
            raw_targets = trg_terms if isinstance(trg_terms, list) else [trg_terms]
            targets = [str(t).strip() for t in raw_targets if str(t).strip()]
            if not targets:
                continue
            cmp_term = src_term.lower() if lowercase else src_term
            cmp_targets = [t.lower() for t in targets] if lowercase else targets
            if cmp_term in s_src and any(t in s_ref for t in cmp_targets):
                valid_terms += 1
                input_count = s_src.count(cmp_term)
                output_count = sum(s_hyp.count(t) for t in cmp_targets)
                aggregated += min(output_count / input_count, 1.0) if input_count else 0.0
    return (aggregated / valid_terms) if valid_terms > 0 else None


def main() -> None:
    ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Scanning WandB runs for Track 2 output files...")
    mapping = scan_wandb_runs()
    logger.info("Found %d Track 2 run(s)", len(mapping))

    if not mapping:
        logger.info("No Track 2 runs found with max_new_tokens=4096. Jobs may not have started yet.")
        sys.exit(0)

    missing_outputs = [p for p in mapping if not (REPO_ROOT / p).exists()]
    if missing_outputs:
        logger.warning(
            "%d output files not yet written (jobs may still be running):",
            len(missing_outputs),
        )
        for p in sorted(missing_outputs)[:5]:
            logger.warning("  %s", p)

    csv_rows: list[dict[str, object]] = []

    for output_rel, meta in sorted(mapping.items()):
        output_path = REPO_ROOT / output_rel
        if not output_path.exists():
            continue

        model_id = meta["model_id"]
        adapter = meta.get("adapter", "")
        base_slug = Path(model_id).name  # e.g. "gemma-4-E2B-it" or "Qwen3.5-9B"
        model_slug = f"{base_slug}-{_adapter_slug(adapter)}" if adapter else base_slug

        input_fname = Path(meta["input_jsonl"]).stem  # e.g. "2023.enzh.noterm"
        parts = input_fname.split(".")
        if len(parts) != 3:
            logger.warning("  SKIP unexpected filename: %s", input_fname)
            continue
        year, pair, mode = parts
        strategy = meta["prompt_strategy"]
        rerank = meta["rerank_strategy"]

        outputs = load_jsonl(output_path)
        if not outputs:
            logger.warning("  EMPTY: %s", output_rel)
            continue

        ref_file = REF_DIR / f"full_data_{year}.jsonl"
        if not ref_file.exists():
            logger.warning("  MISSING ref: %s", ref_file)
            continue
        refs = load_jsonl(ref_file)

        src_lang = PAIR_SRC.get(pair)
        tgt_lang = PAIR_TGT.get(pair)
        if src_lang is None or tgt_lang is None:
            logger.warning("  WARNING: unknown pair %r, skipping %s", pair, output_rel)
            continue

        # Build ref lookup by the *full* (whitespace-normalized) source text.
        # Track 2 has only ~5 docs/pair/year, so exact matching is cheap and
        # removes the prefix-collision ambiguity (two docs sharing a boilerplate
        # opening) entirely. A list per key still surfaces genuine duplicates.
        ref_by_src: dict[str, list[dict[str, Any]]] = {}
        for r in refs:
            key = _norm_src(r.get(src_lang, ""))
            if not key:
                continue  # never index references with an empty source
            ref_by_src.setdefault(key, []).append(r)

        mt_texts: list[str] = []
        src_texts: list[str] = []
        ref_texts: list[str] = []
        term_dicts: list[dict[str, Any]] = []
        proper_dicts: list[dict[str, Any]] = []
        random_dicts: list[dict[str, Any]] = []
        matched_rows: list[tuple[str, str, str]] = []

        unmatched = 0
        for out_row in outputs:
            src_text = out_row.get("src", "")
            src_key = _norm_src(src_text)
            ref_rows = ref_by_src.get(src_key) if src_key else None
            if not ref_rows:
                unmatched += 1
                continue
            if len(ref_rows) > 1:
                logger.warning(
                    "Duplicate reference source in %s: %d refs have identical "
                    "source text; using first.",
                    year,
                    len(ref_rows),
                )
            ref_row = ref_rows[0]
            mt_text = out_row.get("mt", "")
            ref_text = ref_row.get(tgt_lang, "")
            src_texts.append(src_text)
            mt_texts.append(mt_text)
            ref_texts.append(ref_text)
            term_dicts.append(ref_row.get(mode, {}) if mode in ("proper", "random") else {})
            # Official metric always scores the *proper* terms (and separately
            # the random terms) regardless of which mode was shown to the model.
            proper_dicts.append(ref_row.get("proper", {}) or {})
            random_dicts.append(ref_row.get("random", {}) or {})
            matched_rows.append((ref_text, src_text, mt_text))

        if unmatched:
            # An unmatched row means an output document's source did not exactly
            # match any reference — a real problem for ~5-doc/pair/year Track 2,
            # not an expected condition. Surface it loudly and aggregated.
            logger.error(
                "  %d/%d output rows in %s had NO matching reference source and "
                "were DROPPED from the metrics.",
                unmatched,
                len(outputs),
                output_rel,
            )

        if not mt_texts:
            logger.warning("  SKIP (no matched rows): %s", output_rel)
            continue

        chrf_pp = sacrebleu.corpus_chrf(mt_texts, [ref_texts], word_order=2).score  # type: ignore[reportUnknownMemberType]
        # Match the official scorer's tokenizer: "zh" for Traditional Chinese
        # targets, "13a" otherwise (evaluate_track2.py:98).
        bleu_tokenize = "zh" if tgt_lang == "zh" else "13a"
        bleu = sacrebleu.corpus_bleu(mt_texts, [ref_texts], tokenize=bleu_tokenize).score  # type: ignore[reportUnknownMemberType]
        tc = compute_tc(mt_texts, term_dicts, src_texts=src_texts)
        tc_pct = round(tc * 100, 1) if tc is not None else None
        # Official WMT25 term success rate (proper terms; also random for control).
        proper_tsr = term_success_rate(src_texts, mt_texts, ref_texts, proper_dicts)
        random_tsr = term_success_rate(src_texts, mt_texts, ref_texts, random_dicts)
        proper_tsr_pct = round(proper_tsr * 100, 1) if proper_tsr is not None else None
        random_tsr_pct = round(random_tsr * 100, 1) if random_tsr is not None else None

        label = f"{strategy}_k0"
        logger.info(
            "  [%s] %s %4s %7s %18s ChrF++=%0.2f  BLEU=%0.2f  TC=%s  ProperAcc=%s",
            model_slug,
            year,
            pair,
            mode,
            label,
            chrf_pp,
            bleu,
            f"{tc_pct}%" if tc_pct is not None else "N/A",
            f"{proper_tsr_pct}%" if proper_tsr_pct is not None else "N/A",
        )

        # Write enriched file (model slug in filename so multiple models coexist)
        enriched_path = ENRICHED_DIR / f"{year}.{pair}.{mode}.{strategy}.{model_slug}.jsonl"
        with open(enriched_path, "w", encoding="utf-8") as f:
            for ref_text, src_text, mt_text in matched_rows:
                enriched = {"src": src_text, "ref": ref_text, "mt": mt_text}
                f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

        csv_rows.append({
            "model": model_slug,
            "year": year,
            "pair": pair,
            "mode": mode,
            "strategy": strategy,
            "rerank": rerank,
            "n_docs": len(mt_texts),
            "chrf_pp": round(chrf_pp, 2),
            "bleu": round(bleu, 2),
            "tc": tc_pct,
            "proper_term_acc": proper_tsr_pct,
            "random_term_acc": random_tsr_pct,
        })

    if csv_rows:
        csv_path = METRICS_DIR / "track2_quality_metrics.csv"
        fieldnames = ["model", "year", "pair", "mode", "strategy", "rerank", "n_docs", "chrf_pp", "bleu", "tc", "proper_term_acc", "random_term_acc"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted(csv_rows, key=lambda r: (r["model"], r["pair"], r["year"], r["mode"], r["strategy"])))
        logger.info("Saved %d rows → %s", len(csv_rows), csv_path)
    else:
        logger.info("No complete runs to summarise yet.")


if __name__ == "__main__":
    main()
