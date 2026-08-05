"""Unit tests for the SFT loss-masking / truncation fixes (BUG E and BUG F).

These tests exercise the pure helpers in the two training scripts with a small
fake tokenizer, so they need no GPU, no network, and no real ML libraries
(see ``conftest.py`` for the stubbed dependencies).
"""

import importlib

import pytest

term_aware = importlib.import_module("train_term_aware_nmt")
ape = importlib.import_module("train_ape_refiner")


# ---------------------------------------------------------------------------
# Fake tokenizer that mimics a Qwen-style chat template.
# ---------------------------------------------------------------------------

IM_START = 1
IM_END = 2
ROLE = {"user": 3, "assistant": 4}
CONTENT_OFFSET = 1000  # keeps content ids clear of the special ids above


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def _encode(self, text):
        return [CONTENT_OFFSET + ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for m in messages:
            ids += [IM_START, ROLE[m["role"]]]
            ids += self._encode(m["content"])
            ids += [IM_END]
        if add_generation_prompt:
            # assistant generation header, no content, no closing IM_END
            ids += [IM_START, ROLE["assistant"]]
        assert tokenize, "tests only use the tokenized path"
        return ids


@pytest.fixture
def tok():
    return FakeTokenizer()


def _messages(user="translate this source with terms X -> Y", target="translated target"):
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ]


def _expected_prompt_len(tok, messages):
    prompt_ids = tok.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    )
    return len(prompt_ids)


# ---------------------------------------------------------------------------
# BUG E — loss is masked to the assistant/target tokens only.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build", [term_aware.build_training_example, ape.build_training_example])
def test_prompt_span_is_fully_masked(tok, build):
    messages = _messages()
    ex = build(messages, tok, max_length=10_000)
    assert ex is not None

    prompt_len = _expected_prompt_len(tok, messages)

    # Every prompt/source/terminology token (incl. the assistant header) is -100.
    assert ex["labels"][:prompt_len] == [-100] * prompt_len
    assert all(label == -100 for label in ex["labels"][:prompt_len])

    # Only the target tokens carry labels, and they equal the raw input ids.
    assert all(label != -100 for label in ex["labels"][prompt_len:])
    assert ex["labels"][prompt_len:] == ex["input_ids"][prompt_len:]

    # Exactly the target text (+ trailing IM_END) is supervised, nothing else.
    target_ids = tok._encode("translated target") + [IM_END]
    assert ex["labels"][prompt_len:] == target_ids


@pytest.mark.parametrize("build", [term_aware.build_training_example, ape.build_training_example])
def test_source_tokens_never_supervised(tok, build):
    # A distinctive source string; none of its content tokens may be supervised.
    messages = _messages(user="ZZZZZ unique source ZZZZZ", target="tgt")
    ex = build(messages, tok, max_length=10_000)
    source_ids = set(tok._encode("ZZZZZ unique source ZZZZZ"))
    supervised_positions = [
        i for i, label in enumerate(ex["labels"]) if label != -100
    ]
    supervised_ids = {ex["input_ids"][i] for i in supervised_positions}
    assert source_ids.isdisjoint(supervised_ids)


# ---------------------------------------------------------------------------
# BUG F — the target is never silently right-truncated.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build", [term_aware.build_training_example, ape.build_training_example])
def test_oversized_example_is_dropped_not_truncated(tok, build):
    messages = _messages(user="a" * 200, target="the whole target must survive")
    full_len = len(tok.apply_chat_template(messages, tokenize=True))

    # max_length below the full length -> example skipped entirely (returns None),
    # so the target is never clipped.
    ex = build(messages, tok, max_length=full_len - 1)
    assert ex is None


@pytest.mark.parametrize("build", [term_aware.build_training_example, ape.build_training_example])
def test_target_survives_intact_when_it_fits(tok, build):
    target = "the whole target must survive unclipped"
    messages = _messages(user="a" * 200, target=target)
    full_len = len(tok.apply_chat_template(messages, tokenize=True))

    ex = build(messages, tok, max_length=full_len)  # exactly fits
    assert ex is not None
    assert len(ex["input_ids"]) == full_len

    # The full target token sequence is present and unclipped in the labels.
    target_ids = tok._encode(target) + [IM_END]
    assert ex["labels"][-len(target_ids):] == target_ids
    # No label id is missing: supervised label count == target token count.
    assert sum(1 for label in ex["labels"] if label != -100) == len(target_ids)


# ---------------------------------------------------------------------------
# Dataset materialization drops (and counts) oversized examples.
# ---------------------------------------------------------------------------

def test_materialize_dataset_drops_oversized(tok, capsys):
    chunks = [
        {"en": "hello world", "zh": "world", "terms": [("hello", "world")]}
        for _ in range(4)
    ]
    # Tiny max_length -> everything dropped, dataset empty, drop count reported.
    ds = term_aware.materialize_dataset(chunks, tok, max_length=3, epoch_seed=0)
    assert len(ds) == 0
    out = capsys.readouterr().out
    assert "Dropped 4/4" in out

    # Generous max_length -> everything kept, each record fully formed.
    ds = term_aware.materialize_dataset(chunks, tok, max_length=10_000, epoch_seed=0)
    assert len(ds) == len(chunks)
    for rec in ds:
        assert set(rec) == {"input_ids", "attention_mask", "labels"}
        assert len(rec["input_ids"]) == len(rec["labels"]) == len(rec["attention_mask"])


def test_format_chunk_returns_user_and_assistant_messages(tok):
    chunk = {"en": "source text", "zh": "目标", "terms": [("source", "来源")]}
    import random

    messages = term_aware.format_chunk(chunk, random.Random(0), tok)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] in ("目标", "source text")  # target depends on direction


# ---------------------------------------------------------------------------
# Padding collator masks padding positions with -100.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "Collator",
    [term_aware.DataCollatorForCompletionLM, ape.DataCollatorForCompletionLM],
)
def test_collator_pads_and_masks(tok, Collator):
    collator = Collator(tok)
    feats = [
        {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
        {"input_ids": [8, 9], "attention_mask": [1, 1], "labels": [-100, 9]},
    ]
    ids, attn, labels = collator._pad_batch(feats)
    assert ids[1] == [8, 9, tok.pad_token_id]      # padded with pad id
    assert attn[1] == [1, 1, 0]                     # padding not attended
    assert labels[1] == [-100, 9, -100]            # padding label ignored


# ---------------------------------------------------------------------------
# BUG #6 (CodeRabbit) — the generation prompt must be an EXACT prefix; a
# divergent chat template must drop the example, never mask by longest common
# prefix (which would leave post-divergence prompt tokens supervised).
# ---------------------------------------------------------------------------

class DivergentTokenizer(FakeTokenizer):
    """Generation prompt appends a sentinel absent from the full sequence, so
    ``prompt_ids`` is NOT a prefix of the full tokenization."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=False)
        if add_generation_prompt:
            ids = ids + [IM_START, ROLE["assistant"], 777]  # 777 never appears in the full seq
        return ids


@pytest.mark.parametrize("build", [term_aware.build_training_example, ape.build_training_example])
def test_divergent_generation_prompt_is_dropped(build):
    ex = build(_messages(), DivergentTokenizer(), max_length=10_000)
    assert ex is None  # not an exact prefix -> dropped, never mis-masked
