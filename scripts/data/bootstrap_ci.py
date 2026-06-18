#!/usr/bin/env python3
"""
Bootstrap confidence intervals + model-size correlation for Track 2.

Reads the enriched per-document files written by compute_track2_metrics.py
(outputs/enriched/track2/{year}.{pair}.{mode}.{strategy}.{model_slug}.jsonl,
each line {"src","ref","mt"}), pools documents across years within each
(model, pair, mode, strategy) group, and computes document-level bootstrap
confidence intervals for ChrF++ and BLEU. Document-level resampling is the
statistically meaningful unit here (Track 2 has only a handful of documents per
year), and directly answers the grader's "add Conf. Intervals on ChrF++" note.

Also computes Pearson + Spearman correlation between Qwen 3.5 model size and
ChrF++ for the size ablation, with an explicit small-sample caveat so the
report can either quantify the relationship or honestly state n is too small.

Writes outputs/metrics/track2_ci.csv and prints a summary.
"""

import csv
import json
import logging
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
ENRICHED_DIR = REPO_ROOT / "outputs" / "enriched" / "track2"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
OUT_CSV = METRICS_DIR / "track2_ci.csv"

PAIR_TGT = {"enzh": "zh", "zhen": "en"}

N_RESAMPLES = 1000
CONFIDENCE = 0.95
SEED = 42


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_enriched_name(name: str) -> tuple[str, str, str, str, str] | None:
    """Parse {year}.{pair}.{mode}.{strategy}.{model_slug}.jsonl.

    Splits at most 4 times from the left so a model slug that itself contains
    dots (e.g. "Qwen3.5-9B") stays intact.
    """
    if not name.endswith(".jsonl"):
        return None
    stem = name[: -len(".jsonl")]
    parts = stem.split(".", 4)
    if len(parts) != 5:
        return None
    year, pair, mode, strategy, model_slug = parts
    return year, pair, mode, strategy, model_slug


def bootstrap_ci(
    hyps: list[str],
    refs: list[str],
    metric_fn: Callable[[list[str], list[str]], float],
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = SEED,
) -> tuple[float | None, float | None, float | None]:
    """Return (point_estimate, ci_low, ci_high) via document-level bootstrap.

    metric_fn maps (hyps, refs) -> corpus score. CI bounds are percentiles of
    the resampled corpus scores. Returns (point, None, None) when fewer than two
    documents make a CI meaningless.
    """
    n = len(hyps)
    if n == 0:
        return None, None, None
    point = metric_fn(hyps, refs)
    if n < 2:
        return point, None, None
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        samples.append(metric_fn([hyps[k] for k in idx], [refs[k] for k in idx]))
    samples.sort()
    lo_rank = int(((1 - confidence) / 2) * n_resamples)
    hi_rank = int(((1 + confidence) / 2) * n_resamples) - 1
    hi_rank = min(max(hi_rank, 0), n_resamples - 1)
    return point, samples[lo_rank], samples[hi_rank]


def qwen_size_b(model_slug: str) -> float | None:
    """Extract Qwen 3.5 size in billions from a slug like 'Qwen3.5-9B'.

    Only matches the Qwen size-ablation family (base model, no adapter suffix)
    so unrelated models don't pollute the correlation.
    """
    m = re.fullmatch(r"Qwen3\.5-(\d+(?:\.\d+)?)B", model_slug)
    return float(m.group(1)) if m else None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _rank(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # average rank for ties, 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_rank(xs), _rank(ys))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        import sacrebleu
    except ImportError as exc:
        raise SystemExit("sacrebleu is required: pip install sacrebleu") from exc

    if not ENRICHED_DIR.exists():
        raise SystemExit(f"No enriched dir: {ENRICHED_DIR}. Run compute_track2_metrics.py first.")

    # group -> pooled (mt, ref) document lists
    groups: dict[tuple[str, str, str, str], dict[str, list[str]]] = defaultdict(
        lambda: {"mt": [], "ref": []}
    )
    for path in sorted(ENRICHED_DIR.glob("*.jsonl")):
        parsed = parse_enriched_name(path.name)
        if parsed is None:
            logger.warning("SKIP unparseable enriched file: %s", path.name)
            continue
        _year, pair, mode, strategy, model_slug = parsed
        key = (model_slug, pair, mode, strategy)
        for row in load_jsonl(path):
            mt, ref = row.get("mt", ""), row.get("ref", "")
            if mt and ref:
                groups[key]["mt"].append(mt)
                groups[key]["ref"].append(ref)

    if not groups:
        raise SystemExit("No usable enriched documents found.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, object]] = []

    for (model_slug, pair, mode, strategy), docs in sorted(groups.items()):
        hyps, refs = docs["mt"], docs["ref"]
        bleu_tokenize = "zh" if PAIR_TGT.get(pair) == "zh" else "13a"

        def chrf_fn(h: list[str], r: list[str]) -> float:
            return sacrebleu.corpus_chrf(h, [r], word_order=2).score

        def bleu_fn(h: list[str], r: list[str], tok: str = bleu_tokenize) -> float:
            return sacrebleu.corpus_bleu(h, [r], tokenize=tok).score

        chrf_pt, chrf_lo, chrf_hi = bootstrap_ci(hyps, refs, chrf_fn)
        bleu_pt, bleu_lo, bleu_hi = bootstrap_ci(hyps, refs, bleu_fn)

        def fmt(v: float | None) -> str:
            return f"{v:.2f}" if v is not None else "--"

        logger.info(
            "[%s] %s %-7s %-16s n=%d  ChrF++=%s [%s, %s]  BLEU=%s [%s, %s]",
            model_slug, pair, mode, strategy, len(hyps),
            fmt(chrf_pt), fmt(chrf_lo), fmt(chrf_hi),
            fmt(bleu_pt), fmt(bleu_lo), fmt(bleu_hi),
        )
        csv_rows.append({
            "model": model_slug, "pair": pair, "mode": mode, "strategy": strategy,
            "n_docs": len(hyps),
            "chrf_pp": round(chrf_pt, 2) if chrf_pt is not None else None,
            "chrf_ci_low": round(chrf_lo, 2) if chrf_lo is not None else None,
            "chrf_ci_high": round(chrf_hi, 2) if chrf_hi is not None else None,
            "bleu": round(bleu_pt, 2) if bleu_pt is not None else None,
            "bleu_ci_low": round(bleu_lo, 2) if bleu_lo is not None else None,
            "bleu_ci_high": round(bleu_hi, 2) if bleu_hi is not None else None,
        })

    fieldnames = ["model", "pair", "mode", "strategy", "n_docs",
                  "chrf_pp", "chrf_ci_low", "chrf_ci_high",
                  "bleu", "bleu_ci_low", "bleu_ci_high"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    logger.info("Saved %d rows -> %s", len(csv_rows), OUT_CSV)

    # Model-size correlation (Qwen 3.5 ablation), per (pair, mode, strategy).
    logger.info("\n=== Model-size vs ChrF++ correlation (Qwen 3.5 ablation) ===")
    by_cond: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for r in csv_rows:
        size = qwen_size_b(str(r["model"]))
        if size is not None and r["chrf_pp"] is not None:
            by_cond[(str(r["pair"]), str(r["mode"]), str(r["strategy"]))].append(
                (size, float(r["chrf_pp"]))
            )
    any_cond = False
    for (pair, mode, strategy), pts in sorted(by_cond.items()):
        if len(pts) < 2:
            continue
        any_cond = True
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pr = _pearson(xs, ys)
        sr = _spearman(xs, ys)
        caveat = "  (n<4: too few sizes for a reliable claim)" if len(pts) < 4 else ""
        logger.info(
            "%s %-7s %-16s sizes=%s Pearson r=%s Spearman rho=%s%s",
            pair, mode, strategy,
            "/".join(f"{x:g}B" for x in xs),
            f"{pr:.3f}" if pr is not None else "n/a",
            f"{sr:.3f}" if sr is not None else "n/a",
            caveat,
        )
    if not any_cond:
        logger.info("No Qwen3.5 size-ablation groups with >=2 sizes found.")
    logger.info(
        "NOTE: the size ablation has at most 4 points (0.8/2/4/9B); report the "
        "coefficient with this caveat rather than asserting a 'strong correlation'."
    )


if __name__ == "__main__":
    main()
