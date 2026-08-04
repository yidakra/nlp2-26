"""BUG B: list-valued glossary targets must be unwrapped so term-coverage
reranking actually matches (previously ``str(['跡象'])`` -> "['跡象']" never
matched, so reranking always returned candidate 0)."""

from eval import _build_term_matchers, _extract_term_targets, _format_terminology, _score_candidate


def test_list_valued_target_is_unwrapped_to_clean_string():
    targets = _extract_term_targets({"signs": ["跡象"]})
    assert targets == ["跡象"]  # not "['跡象']"


def test_rerank_selects_candidate_containing_the_term():
    matchers = _build_term_matchers(_extract_term_targets({"signs": ["跡象"]}))
    candidates = ["市場出現下跌的标志。", "市場出現下跌的跡象。"]
    scores = [_score_candidate(c, matchers) for c in candidates]
    # Replicates the rerank selection at the term_coverage call site.
    best_idx = max(range(len(candidates)), key=lambda i: scores[i])
    assert best_idx == 1
    assert scores == [0, 1]


def test_multiple_variants_each_match_independently():
    matchers = _build_term_matchers(_extract_term_targets({"signs": ["跡象", "征兆"]}))
    assert _score_candidate("有跡象也有征兆", matchers) == 2
    assert _score_candidate("有跡象", matchers) == 1


def test_format_terminology_shows_no_python_brackets():
    rendered = _format_terminology({"signs": ["跡象", "征兆"]})
    assert "[" not in rendered and "]" not in rendered and "'" not in rendered
    assert "跡象" in rendered and "征兆" in rendered
