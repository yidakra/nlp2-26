#!/usr/bin/env bash
# Submit the full APE (Automatic Post-Editing) pipeline for RQ4.
#
# Stages:
#   1. Create inference inputs for training years (runs locally)
#   2. Submit 10 Qwen3.5-2B draft jobs (training years)
#   3. Submit make_training job (depends on all draft jobs)
#   4. Submit TWO APE refiner training jobs — one per direction (depends on
#      make_training). The en→zh refiner is trained only on zh→en evaluation
#      years and the zh→en refiner only on en→zh evaluation years, so no test
#      document leaks into the matching refiner's training data.
#   5. Submit 30 APE test-inference jobs (depends on training), applying the
#      enzh adapter to enzh test files and the zhen adapter to zhen test files.
#
# PREREQUISITE (Stage 5):
#   Stage 5's second pass post-edits a *test-set* baseline draft for every test
#   file, expected at:
#       outputs/enriched/track2/<year>.<pair>.<mode>.baseline.Qwen3.5-2B.jsonl
#   Nothing in THIS script produces those drafts — they come from the regular
#   Track 2 baseline run on the test set, with Qwen3.5-2B as the model:
#       1) bash scripts/slurm/submit_track2.sh Qwen/Qwen3.5-2B
#       2) (after those jobs finish) python scripts/data/compute_track2_metrics.py
#   The pre-flight check below verifies these exist and FAILS LOUDLY (rather than
#   silently skipping all 30 inference jobs) when they are missing.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_ape_pipeline.sh [adapter_output_dir]
#
# adapter_output_dir is a BASE path; two direction-specific adapters are written
# next to it as <base>.enzh and <base>.zhen.
# Default adapter_output_dir: /gpfs/home6/scur0421/outputs/ape_refiner

set -euo pipefail

ADAPTER_DIR="${1:-/gpfs/home6/scur0421/outputs/ape_refiner}"
ADAPTER_ENZH="${ADAPTER_DIR}.enzh"
ADAPTER_ZHEN="${ADAPTER_DIR}.zhen"
INPUTS_DIR="outputs/ape_train/inputs"
DRAFTS_DIR="outputs/ape_train/drafts"
TRAINING_ENZH="outputs/ape_train/ape_training.enzh.jsonl"
TRAINING_ZHEN="outputs/ape_train/ape_training.zhen.jsonl"
TEST_DATA_DIR="test-data/track2"
ENRICHED_DIR="outputs/enriched/track2"

# ── Stage 0: pre-flight — verify the Stage 5 baseline drafts exist ────────────
# These are checked at submit time (they are NOT produced by stages 2–4), so we
# can fail fast here before queuing 14 GPU jobs whose evaluation would be skipped.
echo "=== Stage 0: pre-flight check for test-set baseline drafts ==="
shopt -s nullglob
preflight_present=0
preflight_missing=()
for input_jsonl in "${TEST_DATA_DIR}"/*.jsonl; do
  fname=$(basename "${input_jsonl}" .jsonl)
  IFS='.' read -r -a parts <<< "${fname}"
  if [[ ${#parts[@]} -ne 3 ]]; then
    continue  # malformed names are reported again in Stage 5
  fi
  draft_jsonl="${ENRICHED_DIR}/${parts[0]}.${parts[1]}.${parts[2]}.baseline.Qwen3.5-2B.jsonl"
  if [[ -f "${draft_jsonl}" ]]; then
    preflight_present=$((preflight_present + 1))
  else
    preflight_missing+=("${draft_jsonl}")
  fi
done

if [[ ${#preflight_missing[@]} -gt 0 ]]; then
  echo "  MISSING ${#preflight_missing[@]} baseline draft(s) (present: ${preflight_present}):" >&2
  for m in "${preflight_missing[@]}"; do echo "    - ${m}" >&2; done
  echo "" >&2
  echo "  These are produced by the Qwen3.5-2B Track 2 baseline run, not by this" >&2
  echo "  pipeline. Generate them first:" >&2
  echo "    1) bash scripts/slurm/submit_track2.sh Qwen/Qwen3.5-2B" >&2
  echo "    2) (after those jobs finish) python scripts/data/compute_track2_metrics.py" >&2
  if [[ ${preflight_present} -eq 0 ]]; then
    echo "" >&2
    echo "  No baseline drafts found at all — aborting before submitting any jobs." >&2
    exit 1
  fi
  echo "" >&2
  echo "  Continuing: the ${preflight_present} test file(s) with a draft will be" >&2
  echo "  submitted in Stage 5; the missing ones above will be skipped." >&2
fi
echo "  Pre-flight: ${preflight_present} baseline draft(s) present."

# ── Stage 1: generate inference inputs ───────────────────────────────────────
echo "=== Stage 1: generating APE training inputs ==="
source .venv/bin/activate
python scripts/data/prepare_ape_data.py \
  --phase make_inputs \
  --inputs-dir "${INPUTS_DIR}"
deactivate 2>/dev/null || true

# ── Stage 2: submit 10 draft jobs ────────────────────────────────────────────
echo "=== Stage 2: submitting draft jobs ==="
DRAFT_JOB_IDS=()

declare -A PAIRS=(
  ["enzh"]="2016 2018 2020 2022 2024"
  ["zhen"]="2015 2017 2019 2021 2023"
)

for pair in enzh zhen; do
  for year in ${PAIRS[$pair]}; do
    inp="${INPUTS_DIR}/${year}.${pair}.proper.jsonl"
    jid=$(sbatch --parsable \
      --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-draft,CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
      scripts/slurm/run_ape_drafts.slurm \
      "${inp}" "${pair}")
    DRAFT_JOB_IDS+=("${jid}")
    echo "  draft job: pair=${pair} year=${year} jid=${jid}"
  done
done

# Build --dependency string for all draft jobs
DRAFT_DEPS=$(printf ":%s" "${DRAFT_JOB_IDS[@]}")
DRAFT_DEPS="afterok${DRAFT_DEPS}"

# ── Stage 3: submit make_training job ────────────────────────────────────────
echo "=== Stage 3: submitting make_training job ==="
PREP_JID=$(sbatch --parsable \
  --dependency="${DRAFT_DEPS}" \
  --job-name=nlp2-ape-prep \
  --partition=rome \
  --ntasks=1 \
  --cpus-per-task=4 \
  --mem=8G \
  --time=00:30:00 \
  --output=nlp2-ape-prep-%j.out \
  --error=nlp2-ape-prep-%j.err \
  --wrap="set -euo pipefail; cd \"$(pwd)\"; source .venv/bin/activate; \
python scripts/data/prepare_ape_data.py \
  --phase make_training \
  --inputs-dir \"${INPUTS_DIR}\" \
  --drafts-dir \"${DRAFTS_DIR}\" \
  --out-dir outputs/ape_train")
echo "  make_training job: jid=${PREP_JID}"

# ── Stage 4: submit TWO APE training jobs (one per direction) ─────────────────
echo "=== Stage 4: submitting APE training jobs (enzh + zhen) ==="
TRAIN_ENZH_JID=$(sbatch --parsable \
  --dependency="afterok:${PREP_JID}" \
  --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-enzh,CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
  scripts/slurm/run_ape_train.slurm \
  "${TRAINING_ENZH}" \
  "${ADAPTER_ENZH}")
echo "  enzh training job: jid=${TRAIN_ENZH_JID}"

TRAIN_ZHEN_JID=$(sbatch --parsable \
  --dependency="afterok:${PREP_JID}" \
  --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-zhen,CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
  scripts/slurm/run_ape_train.slurm \
  "${TRAINING_ZHEN}" \
  "${ADAPTER_ZHEN}")
echo "  zhen training job: jid=${TRAIN_ZHEN_JID}"

# ── Stage 5: submit 30 APE test-inference jobs ───────────────────────────────
echo "=== Stage 5: submitting APE test-inference jobs ==="
shopt -s nullglob
for input_jsonl in "${TEST_DATA_DIR}"/*.jsonl; do
  fname=$(basename "${input_jsonl}" .jsonl)
  IFS='.' read -r -a parts <<< "${fname}"
  if [[ ${#parts[@]} -ne 3 ]]; then
    echo "  SKIP unexpected filename: ${fname}" >&2
    continue
  fi
  year="${parts[0]}"
  pair="${parts[1]}"
  mode="${parts[2]}"

  draft_jsonl="${ENRICHED_DIR}/${year}.${pair}.${mode}.baseline.Qwen3.5-2B.jsonl"
  if [[ ! -f "${draft_jsonl}" ]]; then
    # Already surfaced and explained by the Stage 0 pre-flight above.
    echo "  SKIP missing draft (see Stage 0): ${draft_jsonl}" >&2
    continue
  fi

  # Route each test file to the refiner trained on the OPPOSITE-direction years,
  # so the adapter applied here never saw this document at training time.
  case "${pair}" in
    enzh) adapter="${ADAPTER_ENZH}"; train_dep="${TRAIN_ENZH_JID}" ;;
    zhen) adapter="${ADAPTER_ZHEN}"; train_dep="${TRAIN_ZHEN_JID}" ;;
    *) echo "  SKIP unknown pair: ${pair}" >&2; continue ;;
  esac

  jid=$(sbatch --parsable \
    --dependency="afterok:${train_dep}" \
    --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-infer-${pair}-${year}-${mode},CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
    scripts/slurm/run_ape_inference.slurm \
    "${input_jsonl}" \
    "${pair}" \
    "${draft_jsonl}" \
    "${adapter}")
  echo "  infer: year=${year} pair=${pair} mode=${mode} adapter=${adapter} jid=${jid}"
done

echo ""
echo "Pipeline submitted. Monitor with: squeue -u \$USER"
echo "After inference completes, run:"
echo "  source .venv/bin/activate && python scripts/data/compute_track2_metrics.py"
