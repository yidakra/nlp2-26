#!/usr/bin/env python3
"""
Two-phase data preparation for the APE (Automatic Post-Editing) refiner.

Phase 1 (make_inputs): Reads reference JSONL files and produces inference-ready
  inputs for the training years so Qwen3.5-2B can generate drafts on them.

Phase 2 (make_training): Merges those drafts with reference translations into
  APE training examples: (source, draft, terms, reference). Two direction-
  specific training files are emitted so each refiner can be trained
  independently — matching the paper's two-refiner design.

Cross-year split (no test-set leakage):
  en→zh refiner trains on zhen test years: 2016, 2018, 2020, 2022, 2024
                and is evaluated on enzh test years: 2015, 2017, ..., 2023
  zh→en refiner trains on enzh test years: 2015, 2017, 2019, 2021, 2023
                and is evaluated on zhen test years: 2016, 2018, ..., 2024

Because the reference files are parallel (en+zh for the same document), a single
combined refiner would see, in one direction's training example, the exact text
that is the gold reference for the *other* direction of the same year — full
leakage. Emitting one training file per direction, each drawn only from the
opposite-direction evaluation years, guarantees that no document scored at test
time for a given direction is ever in that direction's refiner training set.
"""

import argparse
import json
from pathlib import Path


ENZH_TRAIN_YEARS = [2016, 2018, 2020, 2022, 2024]
ZHEN_TRAIN_YEARS = [2015, 2017, 2019, 2021, 2023]

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REPO_ROOT / "wmt25-terminology" / "ranking" / "references" / "track2"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(s: str) -> str:
    """Whitespace-normalized source text for row-alignment comparison."""
    return " ".join(str(s).split())


def make_inputs(out_dir: Path) -> None:
    """Create inference-ready JSONL inputs from reference files for training years."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for year in ENZH_TRAIN_YEARS:
        docs = load_jsonl(REF_DIR / f"full_data_{year}.jsonl")
        out = out_dir / f"{year}.enzh.proper.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps({"en": doc["en"], "terms": doc["proper"]}, ensure_ascii=False) + "\n")
        print(f"enzh {year}: {len(docs)} docs → {out}")

    for year in ZHEN_TRAIN_YEARS:
        docs = load_jsonl(REF_DIR / f"full_data_{year}.jsonl")
        out = out_dir / f"{year}.zhen.proper.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps({"zh": doc["zh"], "terms": doc["proper"]}, ensure_ascii=False) + "\n")
        print(f"zhen {year}: {len(docs)} docs → {out}")


def make_training(inputs_dir: Path, drafts_dir: Path, out_dir: Path) -> None:
    """Combine draft outputs with references into per-direction APE training JSONL.

    Emits two files, one per refiner:
      - ape_training.enzh.jsonl  (en→zh refiner; drawn from ENZH_TRAIN_YEARS)
      - ape_training.zhen.jsonl  (zh→en refiner; drawn from ZHEN_TRAIN_YEARS)

    The two training sets are disjoint from the corresponding test partitions, so
    there is no train/test leakage (see module docstring).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    records_by_direction: dict[str, list[dict]] = {"enzh": [], "zhen": []}

    for direction, years, src_key, ref_key in [
        ("enzh", ENZH_TRAIN_YEARS, "en", "zh"),
        ("zhen", ZHEN_TRAIN_YEARS, "zh", "en"),
    ]:
        records = records_by_direction[direction]
        for year in years:
            inp_path = inputs_dir / f"{year}.{direction}.proper.jsonl"
            draft_path = drafts_dir / f"{year}.{direction}.proper.Qwen3.5-2B.jsonl"
            ref_path = REF_DIR / f"full_data_{year}.jsonl"

            if not draft_path.exists():
                print(f"MISSING draft: {draft_path} — skipping")
                continue

            inputs = load_jsonl(inp_path)
            drafts = load_jsonl(draft_path)
            refs = load_jsonl(ref_path)

            if len(inputs) != len(drafts) or len(inputs) != len(refs):
                print(f"Length mismatch {year}.{direction}: inputs={len(inputs)} drafts={len(drafts)} refs={len(refs)} — skipping")
                continue

            for i, (inp, draft_row, ref_row) in enumerate(zip(inputs, drafts, refs)):
                src = inp[src_key]
                # Row-level alignment guard: the equal-length check above does
                # not catch a draft file that was reordered or partially
                # regenerated. The draft row carries the source it was produced
                # from (as "src", or the original language key); assert it lines
                # up with the input/reference source so we never silently train
                # on a (draft, reference) pair from different documents.
                draft_src = draft_row.get("src", draft_row.get(src_key))
                if draft_src is None:
                    raise ValueError(
                        f"Source misalignment in {year}.{direction} row {i}: "
                        f"draft row has no source field, so it cannot be verified "
                        f"against the input. Draft file is malformed or out of sync."
                    )
                if _norm(draft_src) != _norm(src):
                    raise ValueError(
                        f"Source misalignment in {year}.{direction} row {i}: "
                        f"draft source does not match input/reference source. "
                        f"Draft and reference files are out of sync."
                    )
                # The reference file is parallel, so it also carries the source
                # text (src_key). Verify it lines up too, so the (draft, ref)
                # pair is guaranteed to come from the same document even if the
                # reference file was reordered or regenerated out of sync.
                ref_src = ref_row.get(src_key)
                if ref_src is None:
                    raise ValueError(
                        f"Source misalignment in {year}.{direction} row {i}: "
                        f"reference row has no '{src_key}' source field, so the "
                        f"(draft, reference) pair cannot be verified as same-document. "
                        f"Reference file is malformed or out of sync."
                    )
                if _norm(ref_src) != _norm(src):
                    raise ValueError(
                        f"Source misalignment in {year}.{direction} row {i}: "
                        f"reference source does not match input source. "
                        f"Input and reference files are out of sync."
                    )
                records.append({
                    "source": src,
                    "draft": draft_row["mt"],
                    "reference": ref_row[ref_key],
                    "terms": inp["terms"],
                    "direction": direction,
                })
            print(f"{direction} {year}: added {len(inputs)} records")

    total = 0
    for direction, records in records_by_direction.items():
        out = out_dir / f"ape_training.{direction}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total += len(records)
        print(f"{direction} refiner training records: {len(records)} → {out}")
    print(f"\nTotal APE training records: {total}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["make_inputs", "make_training"], required=True)
    parser.add_argument("--inputs-dir", type=Path, default=Path("outputs/ape_train/inputs"))
    parser.add_argument("--drafts-dir", type=Path, default=Path("outputs/ape_train/drafts"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.phase == "make_inputs":
        make_inputs(args.out_dir or args.inputs_dir)
    else:
        make_training(args.inputs_dir, args.drafts_dir, args.out_dir or Path("outputs/ape_train"))


if __name__ == "__main__":
    main()
