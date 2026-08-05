"""BUG A: XCOMET document-level scoring must use genuinely parallel triples,
attach the correct (not whole-document) source, and penalise omissions.

The COMET model is stubbed: each segment is scored by lexical similarity of its
(mt, ref) pair, with an empty hypothesis scoring 0.0 -- mirroring XCOMET's
behaviour of scoring an empty/omitted hypothesis low. No GPU, no network.
"""

import sys
import types
from difflib import SequenceMatcher

import pytest

from eval import Evaluator

DOC_SRC = "The cat sat on the mat. The dog ran in the park. Birds fly high above."
DOC_REF = DOC_SRC  # faithful parallel translation (same script is fine for the stub)


def _seg_score(entry):
    mt = entry["mt"].strip()
    ref = entry["ref"].strip()
    if not mt:
        return 0.0
    if mt == ref:
        return 1.0
    return SequenceMatcher(None, mt, ref).ratio()


class _FakeOutput:
    def __init__(self, scores):
        self.scores = scores
        self.system_score = sum(scores) / len(scores) if scores else 0.0
        self.metadata = types.SimpleNamespace(error_spans=[])


class _FakeModel:
    last_data = None

    def to(self, _dtype):
        return self

    def predict(self, data, batch_size, gpus=1):
        _FakeModel.last_data = list(data)
        return _FakeOutput([_seg_score(d) for d in data])


@pytest.fixture
def evaluator(monkeypatch):
    fake_comet = types.ModuleType("comet")
    fake_comet.download_model = lambda model_id: "stub-path"
    fake_comet.load_from_checkpoint = lambda path: _FakeModel()
    monkeypatch.setitem(sys.modules, "comet", fake_comet)
    _FakeModel.last_data = None
    ev = Evaluator()
    ev.model_path = "stub-path"  # avoid the download call
    return ev


def _system(ev, mt):
    return ev.evaluate([{"src": DOC_SRC, "mt": mt, "ref": DOC_REF}], batch_size=8)["system"]


def test_t1_dropped_sentences_score_lower_than_complete(evaluator):
    """A translation that drops half its sentences must score strictly lower."""
    complete = _system(evaluator, DOC_REF)
    dropped = _system(evaluator, "The cat sat on the mat.")  # only 1 of 3 sentences
    assert dropped < complete
    # Omissions are penalised (empty-MT triples), not dropped: far below full.
    assert dropped < 0.5 < complete


def test_t2_scored_source_is_not_the_whole_document(evaluator):
    """Each scored triple's source must be its own sentence, not the full doc."""
    _system(evaluator, DOC_REF)
    scored = _FakeModel.last_data
    assert scored is not None
    # One triple per reference sentence (3 sentences in the document).
    assert len(scored) == 3
    # No triple reuses the entire document as its source.
    assert all(t["src"] != DOC_SRC for t in scored)
    # Every attached source is a genuine constituent sentence of the document.
    for t in scored:
        assert t["src"] in DOC_SRC and len(t["src"]) < len(DOC_SRC)


def test_t3_identical_mt_and_ref_scores_near_one(evaluator):
    assert _system(evaluator, DOC_REF) >= 0.99
