"""Tests for the APE data-prep leakage control (Bug G) and triple-alignment guard.

No network or GPU: everything runs on a tiny synthetic dataset built in a tmp dir.

The APE refiners follow a cross-year split (see paper method_rq4_ape.tex):
  - odd  years are TESTED en->zh; the en->zh refiner is TRAINED on even years.
  - even years are TESTED zh->en; the zh->en refiner is TRAINED on odd years.
Because the WMT reference files are parallel (en + zh for the same document),
a single combined refiner would ingest, as one direction's training text, the
exact text that is the gold reference for the other direction of the same year.
Emitting one training file per direction (each from the opposite-direction
years) guarantees the disjointness the paper promises.
"""

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "data" / "prepare_ape_data.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("prepare_ape_data", _MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# Fake test partition. Keep the odd/even parity the paper uses.
ENZH_TRAIN = [2016, 2018]  # even years -> en->zh refiner trains here
ZHEN_TRAIN = [2015, 2017]  # odd  years -> zh->en refiner trains here


def _doc_texts(year):
    """Unique, traceable source/reference texts for a year's parallel document."""
    return {
        "en": f"english source text for year {year}",
        "zh": f"中文参考文本 {year}",
        "proper": [{"src": f"term{year}", "tgt": f"术语{year}"}],
    }


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    mod = _load_module()

    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    for year in ENZH_TRAIN + ZHEN_TRAIN:
        _write_jsonl(ref_dir / f"full_data_{year}.jsonl", [_doc_texts(year)])

    monkeypatch.setattr(mod, "REF_DIR", ref_dir)
    monkeypatch.setattr(mod, "ENZH_TRAIN_YEARS", ENZH_TRAIN)
    monkeypatch.setattr(mod, "ZHEN_TRAIN_YEARS", ZHEN_TRAIN)

    inputs_dir = tmp_path / "inputs"
    drafts_dir = tmp_path / "drafts"
    out_dir = tmp_path / "out"

    mod.make_inputs(inputs_dir)

    # Fabricate drafts carrying the source they were produced from, matching the
    # filename convention make_training expects.
    for direction, years, src_key in [
        ("enzh", ENZH_TRAIN, "en"),
        ("zhen", ZHEN_TRAIN, "zh"),
    ]:
        for year in years:
            src = _doc_texts(year)[src_key]
            _write_jsonl(
                drafts_dir / f"{year}.{direction}.proper.Qwen3.5-2B.jsonl",
                [{"src": src, "mt": f"draft-{direction}-{year}"}],
            )

    mod.make_training(inputs_dir, drafts_dir, out_dir)
    return mod, out_dir


def _all_text(records):
    """Every source/draft/reference string in a set of training records."""
    texts = set()
    for r in records:
        texts.add(r["source"])
        texts.add(r["draft"])
        texts.add(r["reference"])
    return texts


def test_two_training_files_produced(prepared):
    mod, out_dir = prepared
    enzh = out_dir / "ape_training.enzh.jsonl"
    zhen = out_dir / "ape_training.zhen.jsonl"
    assert enzh.exists(), "en->zh refiner training file missing"
    assert zhen.exists(), "zh->en refiner training file missing"
    # The old single combined file must NOT be the output any more.
    assert not (out_dir / "ape_training.jsonl").exists()
    # Guard against silently-empty outputs: each file must hold one record per
    # configured training year (otherwise the leakage test below is vacuous).
    enzh_records = mod.load_jsonl(enzh)
    zhen_records = mod.load_jsonl(zhen)
    assert len(enzh_records) == len(ENZH_TRAIN), (
        f"en->zh refiner file has {len(enzh_records)} records, expected {len(ENZH_TRAIN)}"
    )
    assert len(zhen_records) == len(ZHEN_TRAIN), (
        f"zh->en refiner file has {len(zhen_records)} records, expected {len(ZHEN_TRAIN)}"
    )


def test_no_leakage_between_train_and_test(prepared):
    mod, out_dir = prepared

    enzh_records = mod.load_jsonl(out_dir / "ape_training.enzh.jsonl")
    zhen_records = mod.load_jsonl(out_dir / "ape_training.zhen.jsonl")

    # Every record lands in the correct file, drawn from the correct years.
    assert {r["direction"] for r in enzh_records} == {"enzh"}
    assert {r["direction"] for r in zhen_records} == {"zhen"}

    enzh_train_text = _all_text(enzh_records)
    zhen_train_text = _all_text(zhen_records)
    # Non-empty, or the disjointness assertions below would hold vacuously.
    assert enzh_train_text, "en->zh refiner training text is empty"
    assert zhen_train_text, "zh->en refiner training text is empty"

    # Test partition: the enzh refiner is evaluated on odd years (ZHEN_TRAIN),
    # the zhen refiner on even years (ENZH_TRAIN). Collect every text that a
    # document contributes when scored in its test direction.
    def test_doc_texts(years):
        texts = set()
        for year in years:
            d = _doc_texts(year)
            texts.add(d["en"])
            texts.add(d["zh"])
        return texts

    enzh_test_text = test_doc_texts(ZHEN_TRAIN)  # odd years, tested en->zh
    zhen_test_text = test_doc_texts(ENZH_TRAIN)  # even years, tested zh->en

    # The disjointness the paper guarantees: nothing from a document that will be
    # scored for a direction appears in that direction's refiner training data.
    leak_enzh = enzh_train_text & enzh_test_text
    leak_zhen = zhen_train_text & zhen_test_text
    assert not leak_enzh, f"en->zh refiner leaks test docs: {leak_enzh}"
    assert not leak_zhen, f"zh->en refiner leaks test docs: {leak_zhen}"

    # Regression guard for the original combined-file bug: the parallel English
    # source of an even year (en->zh training source) is the *gold reference* when
    # that even year is scored zh->en. It must NOT be in the zhen refiner file.
    for year in ENZH_TRAIN:
        assert _doc_texts(year)["en"] not in zhen_train_text


def test_triple_alignment_guard_rejects_reordered_draft(tmp_path, monkeypatch):
    """A draft whose source does not match the input row must raise, not silently
    train on a mismatched (draft, reference) pair."""
    mod = _load_module()

    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    year = 2016
    # Two documents so a swap produces a genuine source mismatch.
    _write_jsonl(
        ref_dir / f"full_data_{year}.jsonl",
        [
            {"en": "doc one source", "zh": "文档一", "proper": []},
            {"en": "doc two source", "zh": "文档二", "proper": []},
        ],
    )
    monkeypatch.setattr(mod, "REF_DIR", ref_dir)
    monkeypatch.setattr(mod, "ENZH_TRAIN_YEARS", [year])
    monkeypatch.setattr(mod, "ZHEN_TRAIN_YEARS", [])

    inputs_dir = tmp_path / "inputs"
    drafts_dir = tmp_path / "drafts"
    mod.make_inputs(inputs_dir)

    # Drafts in the WRONG order relative to inputs/refs.
    _write_jsonl(
        drafts_dir / f"{year}.enzh.proper.Qwen3.5-2B.jsonl",
        [
            {"src": "doc two source", "mt": "draft two"},
            {"src": "doc one source", "mt": "draft one"},
        ],
    )

    with pytest.raises(ValueError, match="misalignment"):
        mod.make_training(inputs_dir, drafts_dir, tmp_path / "out")
