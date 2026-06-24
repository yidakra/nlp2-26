import argparse
import gc
import json
import logging
import os
import random
from pathlib import Path
import sys
from datetime import datetime, timezone
from typing import Any, cast

import numpy as np
import sacrebleu
import torch
import transformers as tr


logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run translation inference and optional XCOMET evaluation.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it", help="HF model ID")
    parser.add_argument(
        "--src-tgt-pair",
        default="enzh",
        choices=["ende", "enes", "enru", "enzh", "zhen"],
        help="Language direction key",
    )
    parser.add_argument("--adapter", type=Path, default=None, help="Path to adapter")
    parser.add_argument("--input-jsonl", type=Path, help="Path to JSONL inputs")
    parser.add_argument("--output-jsonl", type=Path, default=Path("outputs/inference_outputs.jsonl"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument(
        "--prompt-strategy",
        choices=["baseline", "concise", "strict", "ape"],
        default="baseline",
        help="Prompt style used for inference-time strategy experiments.",
    )
    parser.add_argument(
        "--draft-jsonl",
        type=Path,
        default=None,
        help="JSONL file with draft translations (one per row, field 'mt'). "
             "Required when --prompt-strategy=ape. Each row is merged into the "
             "corresponding input row as a 'draft' field.",
    )
    parser.add_argument(
        "--few-shot-examples-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL file with examples for in-context few-shot prompting.",
    )
    parser.add_argument("--few-shot-k", type=int, default=0, help="Number of few-shot examples per prompt.")
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=1,
        help="Number of sampled candidates per input for optional reranking.",
    )
    parser.add_argument(
        "--rerank-strategy",
        choices=["none", "term_coverage"],
        default="none",
        help="Reranking strategy applied over sampled candidates.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    parser.add_argument("--run-eval", action="store_true", help="Run XCOMET eval if references exist")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable thinking mode (Qwen3 models only)")
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Max tokens for the <think> reasoning block (Qwen3 thinking mode only). "
             "Caps reasoning so remaining tokens are available for the translation.",
    )
    args = parser.parse_args()
    if args.thinking_budget is not None and args.thinking_budget <= 0:
        parser.error("--thinking-budget must be a positive integer.")
    if args.thinking_budget is not None and not args.enable_thinking:
        parser.error("--thinking-budget requires --enable-thinking.")
    if args.prompt_strategy == "ape" and args.draft_jsonl is None:
        parser.error("--prompt-strategy=ape requires --draft-jsonl.")
    return args


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    model_slug = Path(args.model_id).name
    supported_thinking_prefixes = ("qwen3",)
    if args.enable_thinking and not model_slug.lower().startswith(supported_thinking_prefixes):
        logging.warning(
            "--enable-thinking is set but %s is not a Qwen3 model. Thinking mode is only supported for Qwen3 variants, so this flag will be ignored.",
            args.model_id,
        )

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.eval import Evaluator, load_jsonl

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "Weights & Biases is required by default. Install it with `pip install wandb`."
        ) from exc
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError as exc:
        raise RuntimeError(
            "CodeCarbon is required by default. Install it with `pip install codecarbon`."
        ) from exc

    if args.input_jsonl:
        data = load_jsonl(args.input_jsonl, max_samples=args.max_samples)
    else:
        data = [{"en": "Hello, how are you?", "zh": "你好嗎？", "terms": ""}]

    if args.draft_jsonl is not None:
        drafts = load_jsonl(args.draft_jsonl, max_samples=args.max_samples)
        if len(drafts) != len(data):
            raise ValueError(
                f"--draft-jsonl has {len(drafts)} rows but input has {len(data)} rows."
            )
        for i, draft_row in enumerate(drafts):
            if "mt" not in draft_row:
                raise ValueError(f"Missing 'mt' in --draft-jsonl at row {i}.")
            if not str(draft_row["mt"]).strip():
                raise ValueError(f"Empty 'mt' in --draft-jsonl at row {i}.")
        data = [{**row, "draft": drafts[i]["mt"]} for i, row in enumerate(data)]

    few_shot_examples: list[dict[str, Any]] = []
    if args.few_shot_examples_jsonl is not None:
        few_shot_examples = load_jsonl(args.few_shot_examples_jsonl)

    few_shot_k = args.few_shot_k
    if few_shot_k > len(few_shot_examples):
        logging.warning(
            "Requested few_shot_k=%d but only %d few-shot examples were loaded; clamping few_shot_k to %d.",
            args.few_shot_k,
            len(few_shot_examples),
            len(few_shot_examples),
        )
        few_shot_k = len(few_shot_examples)

    seed_value = int(args.seed)
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch_seed = getattr(torch, "manual_seed")
    torch_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.src_tgt_pair}-{Path(args.model_id).name}-{now}"
    codecarbon_output_dir = Path(os.getenv("CODECARBON_OUTPUT_DIR", "outputs/codecarbon"))
    codecarbon_output_dir.mkdir(parents=True, exist_ok=True)
    codecarbon_country_iso = os.getenv("CODECARBON_COUNTRY_ISO_CODE", "NLD")

    model = None
    tokenizer = None
    emissions_tracker = None

    def release_generation_model() -> None:
        nonlocal model, tokenizer
        if model is not None or tokenizer is not None:
            del model, tokenizer
            model = None
            tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "nlp2-26"),
            entity=os.getenv("WANDB_ENTITY"),
            name=run_name,
            group=os.getenv("WANDB_RUN_GROUP", args.src_tgt_pair),
            job_type="inference_eval",
            config={
                "model_id": args.model_id,
                "src_tgt_pair": args.src_tgt_pair,
                "input_jsonl": str(args.input_jsonl) if args.input_jsonl else None,
                "output_jsonl": str(args.output_jsonl),
                "batch_size": args.batch_size,
                "max_samples": args.max_samples,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "prompt_strategy": args.prompt_strategy,
                "few_shot_examples_jsonl": (
                    str(args.few_shot_examples_jsonl) if args.few_shot_examples_jsonl else None
                ),
                "few_shot_k": few_shot_k,
                "num_candidates": args.num_candidates,
                "rerank_strategy": args.rerank_strategy,
                "seed": args.seed,
                "enable_thinking": args.enable_thinking,
                "thinking_budget": args.thinking_budget,
                "draft_jsonl": str(args.draft_jsonl) if args.draft_jsonl else None,
                "adapter": str(args.adapter) if args.adapter else None,
                "run_eval": args.run_eval,
                "codecarbon_output_dir": str(codecarbon_output_dir),
                "codecarbon_country_iso_code": codecarbon_country_iso,
            },
        )

        emissions_tracker = OfflineEmissionsTracker(
            project_name=os.getenv("CODECARBON_PROJECT_NAME", "nlp2-26"),
            output_dir=str(codecarbon_output_dir),
            country_iso_code=codecarbon_country_iso,
            save_to_file=True,
            log_level="warning",
        )
        emissions_tracker.start()
        model_loader = cast(Any, tr.AutoModelForCausalLM)
        model = model_loader.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        if args.adapter is not None:
            from peft import PeftModel
            print(f"Loading LoRA adapter at {args.adapter}")
            model = PeftModel.from_pretrained(model, args.adapter)
            model = model.merge_and_unload()
        tokenizer_loader = cast(Any, tr.AutoTokenizer)
        tokenizer = tokenizer_loader.from_pretrained(args.model_id)

        evaluator = Evaluator()
        outputs = evaluator.generate_translations(
            data,
            model,
            tokenizer,
            args.src_tgt_pair,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            prompt_strategy=args.prompt_strategy,
            few_shot_examples=few_shot_examples,
            few_shot_k=few_shot_k,
            num_candidates=args.num_candidates,
            rerank_strategy=args.rerank_strategy,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            thinking_budget=args.thinking_budget,
        )

        with args.output_jsonl.open("w", encoding="utf-8") as f:
            for row in outputs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(outputs)} outputs to {args.output_jsonl}")
        if wandb.run is not None:
            wandb.log({"num_outputs": len(outputs), "output_jsonl": str(args.output_jsonl)})

        # Log ChrF++ and BLEU to WandB (fast, CPU-only).
        scoreable = [row for row in outputs if row.get("mt") and row.get("ref")]
        if scoreable and wandb.run is not None:
            hyps = [row["mt"] for row in scoreable]
            refs = [[row["ref"] for row in scoreable]]
            chrf_score = sacrebleu.corpus_chrf(hyps, refs, word_order=2).score
            bleu_score = sacrebleu.corpus_bleu(hyps, refs).score
            wandb.log({"chrf_pp": chrf_score, "bleu": bleu_score, "n_scored": len(scoreable)})
            print(f"ChrF++: {chrf_score:.2f}  BLEU: {bleu_score:.2f}  (n={len(scoreable)})")

        # Free generation model memory before loading XCOMET.
        release_generation_model()

        if args.run_eval:
            eval_rows = [row for row in outputs if row.get("src") and row.get("mt") and row.get("ref")]
            if not eval_rows:
                print("Skipping XCOMET: no rows with non-empty src/mt/ref.")
                if wandb.run is not None:
                    wandb.log({"xcomet_skipped": 1})
            else:
                xcomet_gpus_raw = os.getenv("XCOMET_GPUS", "1")
                try:
                    xcomet_gpus = int(xcomet_gpus_raw)
                    if xcomet_gpus < 0:
                        raise ValueError
                except ValueError:
                    logging.warning(
                        "Invalid XCOMET_GPUS value %r; falling back to default value 1.",
                        xcomet_gpus_raw,
                    )
                    xcomet_gpus = 1

                summary = evaluator.evaluate(data=eval_rows, batch_size=args.batch_size, gpus=xcomet_gpus)
                print("XCOMET system score:", summary["system"])
                if wandb.run is not None:
                    wandb.log(
                        {
                            "xcomet_system_score": float(summary["system"]),
                            "xcomet_segments": len(summary.get("segment", [])),
                        }
                    )
    finally:
        if emissions_tracker is not None:
            emissions_kg = emissions_tracker.stop()
            if emissions_kg is not None:
                print(f"CodeCarbon emissions (kgCO2eq): {emissions_kg}")
                if wandb.run is not None:
                    wandb.log({"codecarbon_emissions_kgco2eq": float(emissions_kg)})
        release_generation_model()
        if wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()
