#!/usr/bin/env python3
"""
Train a LoRA APE (Automatic Post-Editing) refiner on Qwen/Qwen3.5-2B.

Reads JSONL with {source, draft, reference, terms, direction} rows and trains
the model to correct draft translations given source text and terminology.
"""

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


LANG_INFO = {
    "enzh": {"src_full": "English", "tgt_full": "Traditional Chinese"},
    "zhen": {"src_full": "Traditional Chinese", "tgt_full": "English"},
}


def format_terminology(terms: object) -> str:
    if not terms:
        return ""
    if isinstance(terms, dict):
        parts = []
        for k, v in terms.items():
            val = v[0] if isinstance(v, list) and v else v
            parts.append(f"{k} -> {val}")
        return "; ".join(parts)
    return str(terms)


def build_example(row: dict, tokenizer) -> list:
    """Return the chat ``messages`` (user instruction + assistant reference).

    Tokenization and loss-masking happen later in
    :func:`build_training_example`.
    """
    direction = row["direction"]
    lang = LANG_INFO[direction]
    terms_str = format_terminology(row.get("terms", {}))

    user_content = (
        f"Post-edit the following machine translation from {lang['src_full']} to {lang['tgt_full']}, "
        "respecting the given terminology. Output only the corrected translation.\n\n"
        f"Source: {row['source']}\n"
        f"Draft translation: {row['draft']}\n"
        f"Terminology: {terms_str}\n\n"
    )
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": row["reference"]},
    ]


def build_training_example(messages, tokenizer, max_length):
    """
    Tokenize a ``user + assistant`` message pair and mask the prompt so the
    training loss is computed **only** over the assistant/target tokens.

    Fixes two bugs in the previous ``{"text": ...}`` pipeline:

    * BUG E (completion-only loss): the prompt span (instruction + source +
      draft + terminology, including the assistant generation header) gets label
      ``-100`` so cross-entropy no longer trains the model to reproduce the
      inputs.
    * BUG F (never silently truncate the target): the reference target sits at
      the end, and ``SFTConfig(max_length=...)`` truncates from the right.
      Instead of clipping the target, we drop the example (returning ``None``)
      when the *full* tokenized sequence exceeds ``max_length``.

    Returns a dict with ``input_ids``/``attention_mask``/``labels`` lists, or
    ``None`` if the example does not fit within ``max_length``.
    """
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True,
    )
    full_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
    )

    # The generation prompt must be an EXACT prefix of the full sequence; a
    # longest-common-prefix fallback would leave prompt tokens after any
    # divergence supervised. Drop examples whose prompt is not a clean prefix.
    prompt_len = len(prompt_ids)
    if list(full_ids[:prompt_len]) != list(prompt_ids):
        return None

    if len(full_ids) > max_length:
        return None
    if prompt_len >= len(full_ids):
        return None

    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    attention_mask = [1] * len(full_ids)
    return {
        "input_ids": list(full_ids),
        "attention_mask": attention_mask,
        "labels": labels,
    }


class DataCollatorForCompletionLM:
    """
    Minimal padding collator for the pre-masked, pre-tokenized examples produced
    by :func:`build_training_example`. Pads ``input_ids``/``attention_mask`` with
    the pad token (and ``0`` attention) and ``labels`` with ``-100``.
    """

    def __init__(self, tokenizer):
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        self.pad_token_id = pad_id

    def _pad_batch(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad)
            labels.append(list(f["labels"]) + [-100] * pad)
        return input_ids, attention_mask, labels

    def __call__(self, features):
        input_ids, attention_mask, labels = self._pad_batch(features)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--training-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="nlp2-26")
    parser.add_argument("--wandb-group", default="ape")
    parser.add_argument("--codecarbon", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be in the open interval (0, 1).")

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in args.training_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    random.shuffle(records)
    print(f"Loaded {len(records)} training records from {args.training_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = []
    dropped = 0
    for r in records:
        messages = build_example(r, tokenizer)
        ex = build_training_example(messages, tokenizer, args.max_length)
        if ex is None:
            dropped += 1
            continue
        examples.append(ex)
    if dropped:
        print(f"Dropped {dropped}/{len(records)} records exceeding "
              f"max_length={args.max_length} (reference target preserved intact, "
              f"never truncated)")
    if len(examples) < 2:
        raise ValueError("Need at least 2 usable training records to create train/val splits.")
    n_val = min(max(1, int(len(examples) * args.val_fraction)), len(examples) - 1)
    train_ds = Dataset.from_list(examples[n_val:])
    val_ds = Dataset.from_list(examples[:n_val])
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    tracker = None
    if args.codecarbon:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(
            output_dir=os.getenv("CODECARBON_OUTPUT_DIR", "outputs/codecarbon"),
            project_name=args.wandb_project,
            country_iso_code=os.getenv("CODECARBON_COUNTRY_ISO_CODE", "NLD"),
        )
        tracker.start()

    if args.wandb:
        import wandb
        wandb.init(
            project=os.getenv("WANDB_PROJECT", args.wandb_project),
            entity=os.getenv("WANDB_ENTITY"),
            group=os.getenv("WANDB_RUN_GROUP", args.wandb_group),
            config=vars(args),
            name=f"ape-{datetime.now().strftime('%Y%m%d-%H%M')}",
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    steps_per_epoch = max(1, len(train_ds) // (args.batch_size * 8))
    eval_steps = max(1, steps_per_epoch // 2)

    training_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=2e-4,
        gradient_accumulation_steps=8,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=["wandb"] if args.wandb else ["none"],
        max_length=args.max_length,
        bf16=True,
        gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_config,
        data_collator=DataCollatorForCompletionLM(tokenizer),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    print(f"Saved adapter to {args.output_dir}")

    if tracker is not None:
        tracker.stop()
    if args.wandb:
        import wandb as _wandb
        if _wandb.run is not None:
            _wandb.finish()


if __name__ == "__main__":
    main()
