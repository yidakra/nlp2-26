import importlib
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING, Callable, cast, Protocol

import torch

logger = logging.getLogger(__name__)

# transformers >= 5.0 removed build_inputs_with_special_tokens from the slow
# XLMRobertaTokenizer, but COMET's encoder still calls it. Add it back only if
# the tokenize class is present and missing the hook.
try:
    import transformers as _tf  # type: ignore[import-untyped]
except ImportError:
    _tf = None  # type: ignore[assignment]
else:
    if hasattr(_tf, "XLMRobertaTokenizer") and not hasattr(
        _tf.XLMRobertaTokenizer, "build_inputs_with_special_tokens"
    ):
        def _xlmr_build_inputs(
            self: Any, ids0: list[int], ids1: list[int] | None = None
        ) -> list[int]:
            bos, eos = self.bos_token_id, self.eos_token_id
            if ids1 is None:
                return [bos] + ids0 + [eos]
            return [bos] + ids0 + [eos, eos] + ids1 + [eos]
        try:
            _tf.XLMRobertaTokenizer.build_inputs_with_special_tokens = (  # type: ignore[attr-defined]
                _xlmr_build_inputs
            )
        except AttributeError as err:
            logging.warning(
                "Unable to patch transformers.XLMRobertaTokenizer.build_inputs_with_special_tokens: %s",
                err,
            )

if TYPE_CHECKING:
    class XCOMETModel(Protocol):
        def predict(self, data: list[dict[str, str]], batch_size: int, gpus: int = 1) -> Any: ...
        def to(self, dtype: Any) -> "XCOMETModel": ...

    class DownloadModelFn(Protocol):
        def __call__(self, model_id: str) -> str: ...

    class LoadFromCheckpointFn(Protocol):
        def __call__(self, path: str) -> XCOMETModel: ...
else:
    XCOMETModel = Any
    DownloadModelFn = Callable[[str], str]
    LoadFromCheckpointFn = Callable[[str], Any]



LANG_INFO = {
    "ende": {"src": "en", "tgt": "de", "src_full": "English", "tgt_full": "German"},
    "enes": {"src": "en", "tgt": "es", "src_full": "English", "tgt_full": "Spanish"},
    "enru": {"src": "en", "tgt": "ru", "src_full": "English", "tgt_full": "Russian"},
    "enzh": {"src": "en", "tgt": "zh", "src_full": "English", "tgt_full": "Traditional Chinese"},
    "zhen": {"src": "zh", "tgt": "en", "src_full": "Traditional Chinese", "tgt_full": "English"},
}

PROMPT_STRATEGIES = {"baseline", "concise", "strict", "ape"}
RERANK_STRATEGIES = {"none", "term_coverage"}


def load_jsonl(path: str | Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


_ALIGN_MIN_SIM = 0.15


def _sentence_similarity(a: str, b: str) -> float:
    """Order-insensitive lexical similarity in [0, 1].

    Uses difflib's ratio on lowercased strings; this operates on characters, so
    it works for both space-delimited (en) and non-segmented (zh) scripts.
    """
    from difflib import SequenceMatcher

    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _align_src_to_ref(src_sents: list[str], ref_sents: list[str]) -> list[str]:
    """Attach the correct source sentence to every reference sentence.

    The source and reference are faithful, order-preserving parallel human
    translations, so they are aligned with a Gale & Church style length model
    (character counts) rather than by content. A monotonic DP chooses 1:1, 1:2
    and 2:1 beads plus insertions/deletions that minimise the deviation from the
    global source/reference length ratio. Every reference sentence receives the
    source text of its bead, so each scored XCOMET triple carries a *genuinely
    parallel* source sentence that fits under XLM-R's 512-token limit -- instead
    of the whole-document source (which the encoder truncated to 510 tokens and
    then reused as the wrong, oversized source for every sentence).

    Returns a list parallel to ``ref_sents``; entry ``i`` is the source span for
    ``ref_sents[i]`` (``""`` when a reference sentence has no source counterpart).
    """
    m, n = len(ref_sents), len(src_sents)
    if m == 0:
        return []
    if n == 0:
        return [""] * m

    src_len = [len(s) for s in src_sents]
    ref_len = [len(r) for r in ref_sents]
    total_src = sum(src_len) or 1
    total_ref = sum(ref_len) or 1
    ratio = total_src / total_ref  # expected source chars per reference char
    # Insertion/deletion penalty (source-character units) discourages dropping
    # or inventing a bead unless the length evidence clearly demands it.
    gap_penalty = 1.0 + 0.5 * ratio

    def bead_cost(i: int, di: int, j: int, dj: int) -> float:
        s = sum(src_len[i : i + di])
        r = sum(ref_len[j : j + dj])
        if dj == 0:  # extra source sentence with no reference (deletion)
            return gap_penalty * (s + 1)
        if di == 0:  # reference sentence with no source (insertion)
            return gap_penalty * (r * ratio + 1)
        return abs(s - r * ratio)

    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    moves = ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1))
    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i][j]
            if cur == inf:
                continue
            for di, dj in moves:
                ni, nj = i + di, j + dj
                if ni > n or nj > m:
                    continue
                cand = cur + bead_cost(i, di, j, dj)
                if cand < dp[ni][nj]:
                    dp[ni][nj] = cand
                    back[ni][nj] = (di, dj)

    src_for_ref = [""] * m
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step is None:  # safety: unreachable cell
            break
        di, dj = step
        span = " ".join(s.strip() for s in src_sents[i - di : i]).strip()
        for r in range(j - dj, j):
            src_for_ref[r] = span
        i -= di
        j -= dj
    return src_for_ref


def _align_mt_to_ref(mt_sents: list[str], ref_sents: list[str]) -> list[str]:
    """Attach the best-matching MT text to every reference sentence.

    Unlike source/reference, the MT may reorder, omit or insert content, so it
    is aligned by *content* similarity with a monotonic DP -- but the DP pivots
    on the reference and emits exactly one entry per reference sentence. Real
    1:1, 2:1 (two MT sentences merged) and 1:2 (one MT sentence split) beads are
    scored by lexical similarity; unmatched MT sentences are skipped and
    unmatched reference sentences receive ``mt=""``. Keeping the empty-MT entries
    is what makes omissions *penalised* -- XCOMET scores an empty hypothesis low
    -- instead of silently dropped, which previously inflated the score of failed
    or partial translations by averaging only the few surviving pairs.

    Returns a list parallel to ``ref_sents``; entry ``i`` is the MT text aligned
    to ``ref_sents[i]`` (``""`` when the MT omits that reference sentence).
    """
    n, m = len(mt_sents), len(ref_sents)
    if m == 0:
        return []
    if n == 0:
        return [""] * m

    neg = float("-inf")
    # dp[i][j] = best reward aligning the first i MT and j reference sentences.
    dp = [[neg] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            cur = dp[i][j]
            if cur == neg:
                continue
            # skip one inserted MT sentence (reasoning preamble, hallucination)
            if i < n and cur + _ALIGN_MIN_SIM > dp[i + 1][j]:
                dp[i + 1][j] = cur + _ALIGN_MIN_SIM
                back[i + 1][j] = (1, 0)
            # reference omitted by the MT -> empty hypothesis, scored low later
            if j < m and cur + _ALIGN_MIN_SIM > dp[i][j + 1]:
                dp[i][j + 1] = cur + _ALIGN_MIN_SIM
                back[i][j + 1] = (0, 1)
            # 1:1, 2:1 (MT merged), 1:2 (MT split across two ref sentences)
            beads = []
            if i + 1 <= n and j + 1 <= m:
                beads.append((1, 1))
            if i + 2 <= n and j + 1 <= m:
                beads.append((2, 1))
            if i + 1 <= n and j + 2 <= m:
                beads.append((1, 2))
            for di, dj in beads:
                mt_span = " ".join(mt_sents[i : i + di])
                ref_span = " ".join(ref_sents[j : j + dj])
                gain = _sentence_similarity(mt_span, ref_span)
                if cur + gain > dp[i + di][j + dj]:
                    dp[i + di][j + dj] = cur + gain
                    back[i + di][j + dj] = (di, dj)

    mt_for_ref = [""] * m
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step is None:  # safety: unreachable cell
            break
        di, dj = step
        if di and dj:  # a real match bead, not a skip
            mt_span = " ".join(s.strip() for s in mt_sents[i - di : i]).strip()
            ref_span = " ".join(ref_sents[j - dj : j])
            if mt_span and _sentence_similarity(mt_span, ref_span) >= _ALIGN_MIN_SIM:
                for r in range(j - dj, j):
                    mt_for_ref[r] = mt_span
        i -= di
        j -= dj
    return mt_for_ref


def _flatten_term_values(value: object) -> list[str]:
    """Flatten a terminology target into clean, individual variant strings.

    Track 2 glossaries map a source term to a *list* of acceptable target
    variants, e.g. ``{"signs": ["跡象"]}``. Rendering such a value with
    ``str`` yields the Python list repr ``"['跡象']"`` (brackets and
    quotes), which never substring-matches a candidate translation -- so
    term-coverage scoring was a no-op and reranking always returned candidate 0.
    Unwrapping the list makes each variant its own clean matcher/prompt string.
    """
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in cast("list[object]", list(value)):
            out.extend(_flatten_term_values(item))
        return out
    text = str(value).strip()
    return [text] if text else []


def _format_terminology(terminology: object) -> str:
    if terminology is None:
        return ""
    if isinstance(terminology, dict):
        term_dict = cast(dict[object, object], terminology)
        if not term_dict:
            return ""
        entries: list[str] = []
        for k, v in term_dict.items():
            variants = _flatten_term_values(v)
            # Show clean variants ("a, b"), never the Python list repr.
            rendered = ", ".join(variants) if variants else str(v).strip()
            entries.append(f"{k!s} -> {rendered}")
        return "; ".join(entries)
    if isinstance(terminology, list):
        term_list = cast(list[object], terminology)
        return "; ".join(str(x) for x in term_list if str(x).strip())
    return str(terminology)


def _extract_term_targets(terminology: object) -> list[str]:
    if isinstance(terminology, dict):
        term_dict = cast(dict[object, object], terminology)
        targets: list[str] = []
        for v in term_dict.values():
            # Unwrap list-valued targets so each variant is its own matcher.
            for variant in _flatten_term_values(v):
                targets.append(variant.lower())
        return targets

    values: list[str] = []
    if isinstance(terminology, list):
        term_list = cast(list[object], terminology)
        values = [str(x) for x in term_list]
    elif terminology is not None:
        values = str(terminology).replace(";", "\n").split("\n")

    targets = []
    for item in values:
        text = item.strip()
        if not text:
            continue
        if "->" in text:
            text = text.split("->", 1)[1].strip()
        targets.append(text.lower())
    return targets


def _build_term_matchers(term_targets: list[str]) -> list[tuple[str, "re.Pattern[str] | None"]]:
    def use_ascii_token_boundary(text: str) -> bool:
        return text.isascii() and any(ch.isalnum() or ch == "_" for ch in text)

    matchers: list[tuple[str, re.Pattern[str] | None]] = []
    for target in term_targets:
        if not target:
            continue
        pattern: re.Pattern[str] | None = None
        if use_ascii_token_boundary(target):
            pattern = re.compile(
                r"(?<![A-Za-z0-9_])" + re.escape(target) + r"(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
        matchers.append((target, pattern))
    return matchers


def _score_candidate(
    candidate: str, term_matchers: list[tuple[str, "re.Pattern[str] | None"]]
) -> int:
    if not term_matchers:
        return 0
    score = 0
    lower_candidate = candidate.lower()
    for target, pattern in term_matchers:
        # Boundary-aware matching for Latin-like terms; substring fallback for
        # scripts/punctuation where word boundaries are unreliable (e.g. zh).
        if pattern is not None:
            matched = bool(pattern.search(candidate))
        else:
            matched = target in lower_candidate
        if matched:
            score += 1
    return score


def _build_prompt(
    prompt_strategy: str,
    lang: dict[str, str],
    source: str,
    terminology: str,
    few_shot_block: str,
    draft: str = "",
) -> str:
    if prompt_strategy == "ape":
        return (
            f"Post-edit the following machine translation from {lang['src_full']} to {lang['tgt_full']}, "
            "respecting the given terminology. Output only the corrected translation.\n\n"
            f"{few_shot_block}"
            f"Source: {source}\n"
            f"Draft translation: {draft}\n"
            f"Terminology: {terminology}\n\n"
        )
    if prompt_strategy == "baseline":
        # BUG D fix: baseline is a TRUE terminology-free control. It injects no
        # terminology block and no terminology instruction for ANY input mode
        # (proper/random/none), so it is a genuine ablation against the
        # terminology-injecting strategies (strict/concise/ape) rather than a
        # mere rewording of the same term-injecting prompt.
        instruction = (
            f"Translate the following sentence from {lang['src_full']} to {lang['tgt_full']}. "
            "Output the translation and nothing else."
        )
        return f"{instruction}\n\n{few_shot_block}Source: {source}\n\n"
    if prompt_strategy == "concise":
        instruction = (
            f"Translate from {lang['src_full']} to {lang['tgt_full']}. "
            "Use the terminology when provided. Return only the translation."
        )
    elif prompt_strategy == "strict":
        instruction = (
            f"Translate from {lang['src_full']} to {lang['tgt_full']}. "
            "Terminology constraints are mandatory and must be followed exactly when applicable. "
            "Return only the translation text."
        )
    else:  # defensive default; PROMPT_STRATEGIES currently has no other member.
        instruction = (
            f"Translate the following sentence from {lang['src_full']} to {lang['tgt_full']}, "
            "respecting the given terminology. Output the translation and nothing else."
        )
    return (
        f"{instruction}\n\n"
        f"{few_shot_block}"
        f"Source: {source}\n"
        f"Terminology: {terminology}\n\n"
    )


class Evaluator:
    def __init__(self, comet_model_id: str = "Unbabel/XCOMET-XL"):
        self.comet_model_id = comet_model_id
        self.model_path: str | None = None

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences, auto-detecting Chinese vs. Latin script."""
        def contains_han(characters: str) -> bool:
            try:
                import regex as _regex  # type: ignore[import-untyped]
            except ImportError:
                return any('一' <= c <= '鿿' for c in characters)
            try:
                return bool(_regex.search(r'\p{Han}', characters))
            except Exception:
                return any('一' <= c <= '鿿' for c in characters)

        if contains_han(text):
            parts = re.split(r'(?<=[。！？；…])', text.strip())
            return [p.strip() for p in parts if p.strip()]
        try:
            import nltk  # type: ignore[import-untyped]
            try:
                nltk.data.find('tokenizers/punkt_tab')  # type: ignore[reportUnknownMemberType]
            except LookupError:
                logger.info("NLTK tokenizer data not found; downloading punkt_tab resource.")
                nltk.download('punkt_tab', quiet=True)  # type: ignore[reportUnknownMemberType]
            return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]  # type: ignore[reportUnknownMemberType]
        except Exception:
            parts = re.split(r'(?<=[.!?])\s+', text.strip())
            return [p.strip() for p in parts if p.strip()]

    def evaluate(
        self,
        data: list[dict[str, str]],
        batch_size: int,
        gpus: int = 1,
        sentence_level: bool = True,
    ) -> dict[str, Any]:
        """
        Evaluate model outputs using XCOMET.
        Expects data as dict entries with "src", "mt", and "ref" keys.

        When sentence_level=True (default), each document is split into sentences
        and scored individually; per-document scores are averaged. This avoids the
        512-token encoder limit for document-level inputs.
        """
        comet_module = cast(Any, importlib.import_module("comet"))
        download_model: DownloadModelFn = cast(
            DownloadModelFn, comet_module.download_model
        )
        load_from_checkpoint: LoadFromCheckpointFn = cast(
            LoadFromCheckpointFn, comet_module.load_from_checkpoint
        )

        model_path: str = self.model_path or download_model(self.comet_model_id)
        self.model_path = model_path

        model: XCOMETModel = load_from_checkpoint(model_path)
        model = model.to(torch.bfloat16)

        if not sentence_level:
            model_output = model.predict(data, batch_size=batch_size, gpus=gpus)
            return {
                "segment": model_output.scores,
                "system": model_output.system_score,
                "error": model_output.metadata.error_spans,
            }

        # Expand each document into genuinely parallel (src, mt, ref) sentence
        # triples -- one per reference sentence -- preserving doc boundaries.
        #   * ref<->src: order-preserving length alignment attaches each
        #     reference sentence's TRUE source sentence (not the whole document),
        #     so every triple fits under XLM-R's 512-token limit.
        #   * mt<->ref: content alignment pivoted on the reference. A reference
        #     the MT omits keeps an empty hypothesis (mt="") so XCOMET scores it
        #     low; omissions are penalised, not silently dropped.
        expanded: list[dict[str, str]] = []
        boundaries: list[tuple[int, int]] = []
        for row in data:
            src_sents = self._split_sentences(row["src"])
            mt_sents = self._split_sentences(row["mt"])
            ref_sents = self._split_sentences(row["ref"])
            src_for_ref = _align_src_to_ref(src_sents, ref_sents)
            # A reference sentence with no aligned source (a rare insertion)
            # borrows the nearest aligned source span, so every triple keeps a
            # genuine, sentence-sized source -- never the truncated/reused
            # whole-document source the sentence alignment exists to eliminate.
            if any(src_for_ref) and not all(src_for_ref):
                last = ""
                for k in range(len(src_for_ref)):
                    if src_for_ref[k]:
                        last = src_for_ref[k]
                    else:
                        src_for_ref[k] = last
                nxt = ""
                for k in range(len(src_for_ref) - 1, -1, -1):
                    if src_for_ref[k]:
                        nxt = src_for_ref[k]
                    elif nxt:
                        src_for_ref[k] = nxt
            mt_for_ref = _align_mt_to_ref(mt_sents, ref_sents)
            if len(mt_sents) != len(ref_sents):
                logging.warning(
                    "Sentence count mismatch: src=%d mt=%d ref=%d; scoring %d reference triple(s)",
                    len(src_sents), len(mt_sents), len(ref_sents), len(ref_sents),
                )
            start = len(expanded)
            for r_idx, ref_sent in enumerate(ref_sents):
                src_sent = src_for_ref[r_idx]
                expanded.append({"src": src_sent, "mt": mt_for_ref[r_idx], "ref": ref_sent})
            boundaries.append((start, len(expanded)))

        if not expanded:
            return {"segment": [0.0 for _ in data], "system": 0.0, "error": []}

        model_output = model.predict(expanded, batch_size=batch_size, gpus=gpus)
        all_scores: list[float] = model_output.scores

        doc_scores: list[float] = []
        for start, end in boundaries:
            if end > start:
                doc_scores.append(sum(all_scores[start:end]) / (end - start))
            else:
                doc_scores.append(0.0)

        # System score is the mean over ALL reference-sentence triples (not a
        # mean of per-document means): every omission contributes an empty-MT
        # triple that drags the system score down.
        system_score: float = sum(all_scores) / len(all_scores) if all_scores else 0.0
        error_spans = []
        if hasattr(model_output, "metadata") and hasattr(model_output.metadata, "error_spans"):
            error_spans = model_output.metadata.error_spans
        return {"segment": doc_scores, "system": system_score, "error": error_spans}

    def generate_translations(
        self,
        inputs: list[dict[str, Any]],
        model: Any,
        tokenizer: Any,
        src_tgt_pair: str,
        batch_size: int = 2,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.8,
        prompt_strategy: str = "baseline",
        few_shot_examples: list[dict[str, Any]] | None = None,
        few_shot_k: int = 0,
        num_candidates: int = 1,
        rerank_strategy: str = "none",
        seed: int = 42,
        enable_thinking: bool = False,
        thinking_budget: int | None = None,
    ) -> list[dict[str, str]]:
        """
        Generate translations for input examples.
        Each input row should contain the source language key, optional target key, and optional "terms".
        """
        if src_tgt_pair not in LANG_INFO:
            raise ValueError(f"Unknown src_tgt_pair '{src_tgt_pair}'. Expected one of: {list(LANG_INFO)}")
        if prompt_strategy not in PROMPT_STRATEGIES:
            raise ValueError(
                f"Invalid prompt_strategy '{prompt_strategy}'. "
                f"Allowed values: {sorted(PROMPT_STRATEGIES)}"
            )
        if rerank_strategy not in RERANK_STRATEGIES:
            raise ValueError(
                f"Invalid rerank_strategy '{rerank_strategy}'. "
                f"Allowed values: {sorted(RERANK_STRATEGIES)}"
            )
        if num_candidates < 1:
            raise ValueError("num_candidates must be >= 1")
        effective_num_candidates = num_candidates
        if rerank_strategy == "none" and num_candidates > 1:
            logging.warning(
                "rerank_strategy='none' with num_candidates=%d wastes decode work; using num_candidates=1.",
                num_candidates,
            )
            effective_num_candidates = 1

        lang = LANG_INFO[src_tgt_pair]
        outputs: list[dict[str, str]] = []

        def filter_terminology_by_source(terminology: object, source: str) -> object:
            """Retain only terms whose source side appears in the source text.

            For large glossaries (e.g. Track 2 proper condition with 1000+ entries),
            including all terms in the prompt exceeds GPU memory. Filtering to source-
            present terms is both memory-safe and semantically correct: terms absent
            from the source cannot be applied anyway.
            """
            if not isinstance(terminology, dict):
                return terminology
            term_dict = cast(dict[object, object], terminology)
            if not term_dict:
                return term_dict

            source_lower = source.lower()
            term_targets = [str(k).strip() for k in term_dict.keys() if str(k).strip()]
            matcher_map: dict[str, re.Pattern[str] | None] = {}
            for matcher_target, pattern in _build_term_matchers(term_targets):
                if matcher_target not in matcher_map:
                    matcher_map[matcher_target] = pattern

            filtered: dict[object, object] = {}
            for k, v in term_dict.items():
                target = str(k).strip()
                if not target:
                    continue
                pattern = matcher_map.get(target)
                if pattern is not None:
                    matched = bool(pattern.search(source))
                else:
                    matched = target.lower() in source_lower
                if matched:
                    filtered[k] = v

            return filtered

        def build_few_shot_block(rng: random.Random) -> str:
            if not few_shot_examples or few_shot_k <= 0:
                return ""
            usable = [
                ex
                for ex in few_shot_examples
                if ex.get(lang["src"]) and ex.get(lang["tgt"])
            ]
            if not usable:
                return ""

            sample_size = min(few_shot_k, len(usable))
            shots = rng.sample(usable, sample_size)
            lines = ["Examples:"]
            for idx, ex in enumerate(shots, start=1):
                shot_terms = _format_terminology(ex.get("terms", ""))
                lines.extend(
                    [
                        f"Example {idx} Source: {ex.get(lang['src'], '')}",
                        f"Example {idx} Terminology: {shot_terms}",
                        f"Example {idx} Translation: {ex.get(lang['tgt'], '')}",
                    ]
                )
            return "\n".join(lines) + "\n\n"

        for batch_start in range(0, len(inputs), batch_size):
            batch_inputs = inputs[batch_start : batch_start + batch_size]
            prompts: list[str] = []
            sources: list[str] = []
            targets: list[str] = []
            term_matchers_batch: list[list[tuple[str, re.Pattern[str] | None]]] = []

            for row_idx, entry in enumerate(batch_inputs):
                source = entry.get(lang["src"], "")
                target = entry.get(lang["tgt"], "")
                raw_terminology = entry.get("terms", "")
                filtered_terminology = filter_terminology_by_source(raw_terminology, source)
                terminology = _format_terminology(filtered_terminology)
                rng = random.Random(seed + batch_start + row_idx)  # noqa: S311 - deterministic sampling, not crypto.
                few_shot_block = build_few_shot_block(rng)

                draft = entry.get("draft", "")
                sources.append(source)
                targets.append(target)
                # Rerank matchers must use the SAME source-filtered terminology
                # that is injected into the prompt and reported by the metric --
                # scoring against the full (1000+ entry) glossary would credit
                # candidates for unrelated terms not present in this source.
                term_targets = _extract_term_targets(filtered_terminology)
                term_matchers_batch.append(_build_term_matchers(term_targets))
                prompts.append(_build_prompt(prompt_strategy, lang, source, terminology, few_shot_block, draft))

            messages_list = [[{"role": "user", "content": prompt}] for prompt in prompts]
            thinking_kwargs: dict[str, Any] = {}
            if enable_thinking and thinking_budget is not None:
                validated_thinking_budget = thinking_budget
                if max_new_tokens <= 1:
                    logger.warning(
                        "Ignoring thinking_budget=%s because max_new_tokens=%s leaves no room for translation output.",
                        thinking_budget,
                        max_new_tokens,
                    )
                else:
                    if validated_thinking_budget <= 0:
                        logger.warning(
                            "Clamping non-positive thinking_budget=%s to 1.",
                            thinking_budget,
                        )
                        validated_thinking_budget = 1
                    if validated_thinking_budget >= max_new_tokens:
                        logger.warning(
                            "Clamping thinking_budget=%s to %s so generation leaves room for translation output.",
                            thinking_budget,
                            max_new_tokens - 1,
                        )
                        validated_thinking_budget = max_new_tokens - 1
                    thinking_kwargs["thinking_budget"] = validated_thinking_budget
            texts = [
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    **thinking_kwargs,
                )
                for messages in messages_list
            ]

            # Set left-padding for batched generation
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(
                next(model.parameters()).device
            )

            candidates_per_input: list[list[str]] = [[] for _ in batch_inputs]
            current_batch_size = len(batch_inputs)
            model_device = next(model.parameters()).device
            cuda_devices = (
                [model_device.index if model_device.index is not None else torch.cuda.current_device()]
                if model_device.type == "cuda"
                else []
            )
            for candidate_idx in range(effective_num_candidates):
                candidate_seed = seed + batch_start + candidate_idx
                with torch.random.fork_rng(devices=cuda_devices):  # pyright: ignore[reportUnknownMemberType]
                    torch.manual_seed(candidate_seed)  # pyright: ignore[reportUnknownMemberType]
                    if model_device.type == "cuda":
                        torch.cuda.manual_seed_all(candidate_seed)
                    generated_ids = model.generate(
                        **model_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        num_return_sequences=1,
                    )

                for i in range(current_batch_size):
                    input_ids_len = model_inputs.input_ids[i].shape[0]
                    output_ids = generated_ids[i, input_ids_len:].tolist()
                    decoded = tokenizer.decode(output_ids, skip_special_tokens=False).strip("\n")
                    if enable_thinking:
                        decoded = re.sub(r"<think>.*?</think>\s*", "", decoded, flags=re.DOTALL)
                        if "<think>" in decoded and "</think>" not in decoded:
                            decoded = decoded[: decoded.index("<think>")]
                    decoded = decoded.strip()
                    skip_special_tokens_requested = True
                    if skip_special_tokens_requested:
                        for token in tokenizer.all_special_tokens:
                            decoded = decoded.replace(token, "")
                        decoded = decoded.strip()
                    candidates_per_input[i].append(decoded)

            for i in range(current_batch_size):
                selected_mt = candidates_per_input[i][0]
                # BUG C (metric circularity, intentional & documented): the
                # term_coverage rerank objective below (_score_candidate =
                # count of glossary target variants present) is THE SAME
                # measure later reported as the term-coverage (TC) metric.
                # Selecting the candidate that maximises term presence therefore
                # directly optimises the reported TC number, so a TC gain from
                # this reranker is NOT independent evidence of quality. Any TC
                # result produced with rerank_strategy="term_coverage" MUST be
                # read alongside the independent quality metrics (XCOMET / BLEU /
                # ChrF); this is a reporting caveat, not a code defect, so no
                # further code change is made here.
                if rerank_strategy == "term_coverage" and len(candidates_per_input[i]) > 1:
                    best_idx = max(
                        range(len(candidates_per_input[i])),
                        key=lambda idx: _score_candidate(candidates_per_input[i][idx], term_matchers_batch[i]),
                    )
                    selected_mt = candidates_per_input[i][best_idx]

                outputs.append(
                    {
                        "src": sources[i],
                        "ref": targets[i],
                        "mt": selected_mt,
                    }
                )

        return outputs
