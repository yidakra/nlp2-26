#!/usr/bin/env bash
# Submit the full APE (Automatic Post-Editing) pipeline for RQ4.
#
# Stages:
#   1. Create inference inputs for training years (runs locally)
#   2. Submit 10 Qwen3.5-2B draft jobs (training years)
#   3. Submit make_training job (depends on all draft jobs)
#   4. Submit APE refiner training job (depends on make_training)
#   5a. Submit 30 baseline Qwen3.5-2B test-inference jobs (the APE first pass)
#   5b. Submit enrichment job that turns those baseline runs into the enriched
#       test-set drafts (depends on all of 5a)
#   6. Submit 30 APE refiner test-inference jobs (depends on training AND 5b)
#
# PREREQUISITE CHAIN for Stage 6 (APE second pass) — IMPORTANT:
#   Stage 6 runs the APE refiner over each Track 2 test file, feeding it a
#   *baseline draft* via --draft-jsonl. Those drafts are the enriched files:
#
#       outputs/enriched/track2/{year}.{pair}.{mode}.baseline.Qwen3.5-2B.jsonl
#
#   They are NOT produced by Stages 2-4 (those only draft/train on the TRAINING
#   years). They come from a separate chain that this script now wires up
#   explicitly as Stages 5a + 5b:
#
#       (5a) baseline Qwen3.5-2B inference on every test-data/track2/*.jsonl
#            (via run_inference_eval.slurm, model Qwen/Qwen3.5-2B,
#             --prompt-strategy baseline, --max-new-tokens 4096), which writes
#            outputs/*.jsonl plus a wandb/run-*/files/wandb-metadata.json
#       (5b) scripts/data/compute_track2_metrics.py, which scans the wandb
#            metadata and writes the enriched drafts above. The bare model
#            (no adapter) yields the "baseline.Qwen3.5-2B" filename slug Stage 6
#            depends on.
#
#   If you skip Stages 5a/5b (see SKIP_BASELINE_DRAFTS below), every enriched
#   draft must already exist on disk or Stage 6 will refuse to submit.
#
# Options (environment variables):
#   SKIP_BASELINE_DRAFTS=1  Do not regenerate the baseline test drafts in this
#                           run. Stage 6 then requires every enriched draft to
#                           already exist; if any are missing the script aborts
#                           loudly before submitting a partial Stage 6.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_ape_pipeline.sh [adapter_output_dir]
#
# Default adapter_output_dir: /gpfs/home6/scur0421/outputs/ape_refiner

set -euo pipefail

ADAPTER_DIR="${1:-/gpfs/home6/scur0421/outputs/ape_refiner}"
INPUTS_DIR="outputs/ape_train/inputs"
DRAFTS_DIR="outputs/ape_train/drafts"
TRAINING_JSONL="outputs/ape_train/ape_training.jsonl"
TEST_DATA_DIR="test-data/track2"
ENRICHED_DIR="outputs/enriched/track2"
SKIP_BASELINE_DRAFTS="${SKIP_BASELINE_DRAFTS:-0}"
BASELINE_MODEL_ID="Qwen/Qwen3.5-2B"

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

# ── Stage 4: submit APE training job ─────────────────────────────────────────
echo "=== Stage 4: submitting APE training job ==="
TRAIN_JID=$(sbatch --parsable \
  --dependency="afterok:${PREP_JID}" \
  --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape,CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
  scripts/slurm/run_ape_train.slurm \
  "${TRAINING_JSONL}" \
  "${ADAPTER_DIR}")
echo "  training job: jid=${TRAIN_JID}"

# ── Helper: enumerate the (year pair mode input_jsonl draft_jsonl) test tuples ─
# Echoes one line per Track 2 test file: "year pair mode input_jsonl draft_jsonl".
# Files whose name does not match {year}.{pair}.{mode} are skipped with a warning.
emit_test_tuples() {
  shopt -s nullglob
  for input_jsonl in "${TEST_DATA_DIR}"/*.jsonl; do
    fname=$(basename "${input_jsonl}" .jsonl)
    IFS='.' read -r -a parts <<< "${fname}"
    if [[ ${#parts[@]} -ne 3 ]]; then
      echo "  SKIP unexpected filename: ${fname}" >&2
      continue
    fi
    local year="${parts[0]}" pair="${parts[1]}" mode="${parts[2]}"
    local draft_jsonl="${ENRICHED_DIR}/${year}.${pair}.${mode}.baseline.Qwen3.5-2B.jsonl"
    printf '%s %s %s %s %s\n' "${year}" "${pair}" "${mode}" "${input_jsonl}" "${draft_jsonl}"
  done
}

# ── Stage 5a/5b: produce the enriched baseline test drafts ───────────────────
# Stage 6 needs an enriched baseline Qwen3.5-2B draft per test file. Unless the
# caller opts out, generate them here: baseline inference on every test file,
# then a metrics/enrichment job that turns those runs into enriched drafts.
ENRICH_JID=""
if [[ "${SKIP_BASELINE_DRAFTS}" != "1" ]]; then
  echo "=== Stage 5a: submitting baseline Qwen3.5-2B test-inference jobs ==="
  BASELINE_JOB_IDS=()
  while read -r year pair mode input_jsonl draft_jsonl; do
    jid=$(sbatch --parsable \
      --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-baseline-${pair}-${year}-${mode},CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
      scripts/slurm/run_inference_eval.slurm \
      "${input_jsonl}" \
      "${pair}" \
      "${BASELINE_MODEL_ID}" \
      --prompt-strategy baseline \
      --max-new-tokens 4096 \
      --temperature 0.7 \
      --top-p 0.8 \
      --seed 42)
    BASELINE_JOB_IDS+=("${jid}")
    echo "  baseline: year=${year} pair=${pair} mode=${mode} jid=${jid}"
  done < <(emit_test_tuples)

  if [[ ${#BASELINE_JOB_IDS[@]} -eq 0 ]]; then
    echo "ERROR: no Track 2 test files found under ${TEST_DATA_DIR}; cannot build baseline drafts." >&2
    exit 1
  fi

  BASELINE_DEPS=$(printf ":%s" "${BASELINE_JOB_IDS[@]}")
  BASELINE_DEPS="afterok${BASELINE_DEPS}"

  echo "=== Stage 5b: submitting baseline enrichment job ==="
  # compute_track2_metrics.py takes no CLI args: it scans wandb/ metadata for the
  # baseline runs above and writes the enriched drafts Stage 6 consumes.
  ENRICH_JID=$(sbatch --parsable \
    --dependency="${BASELINE_DEPS}" \
    --job-name=nlp2-ape-enrich \
    --partition=rome \
    --ntasks=1 \
    --cpus-per-task=4 \
    --mem=8G \
    --time=00:30:00 \
    --output=nlp2-ape-enrich-%j.out \
    --error=nlp2-ape-enrich-%j.err \
    --wrap="set -euo pipefail; cd \"$(pwd)\"; source .venv/bin/activate; \
python scripts/data/compute_track2_metrics.py")
  echo "  enrichment job: jid=${ENRICH_JID}"
else
  echo "=== Stage 5a/5b: SKIP_BASELINE_DRAFTS=1 — not regenerating baseline drafts ==="
  echo "    Stage 6 will require every enriched draft to already exist on disk."
fi

# ── Stage 6: submit 30 APE refiner test-inference jobs ───────────────────────
echo "=== Stage 6: submitting APE refiner test-inference jobs ==="

# Build the Stage 6 dependency list. Always wait for training; if we generated
# the baseline drafts in this run, also wait for the enrichment job.
STAGE6_DEPS="afterok:${TRAIN_JID}"
if [[ -n "${ENRICH_JID}" ]]; then
  STAGE6_DEPS="${STAGE6_DEPS}:${ENRICH_JID}"
fi

# Fail-loud guard: when we are NOT regenerating the drafts in this run, every
# enriched draft must already exist. Collect any that are missing and abort with
# a single, impossible-to-miss error rather than silently submitting a partial
# (and therefore unevaluated) Stage 6.
MISSING_DRAFTS=()
TEST_TUPLES=()
while read -r year pair mode input_jsonl draft_jsonl; do
  TEST_TUPLES+=("${year} ${pair} ${mode} ${input_jsonl} ${draft_jsonl}")
  if [[ "${SKIP_BASELINE_DRAFTS}" == "1" && ! -f "${draft_jsonl}" ]]; then
    MISSING_DRAFTS+=("${draft_jsonl}")
  fi
done < <(emit_test_tuples)

if [[ ${#MISSING_DRAFTS[@]} -gt 0 ]]; then
  {
    echo ""
    echo "ERROR: SKIP_BASELINE_DRAFTS=1 but ${#MISSING_DRAFTS[@]} enriched baseline draft(s) are missing."
    echo "Stage 6 (APE refiner inference) cannot run without them. Missing files:"
    for d in "${MISSING_DRAFTS[@]}"; do
      echo "    ${d}"
    done
    echo ""
    echo "Produce them with the prerequisite chain (or re-run WITHOUT SKIP_BASELINE_DRAFTS):"
    echo "  1) Baseline Qwen3.5-2B inference on each test-data/track2/*.jsonl, e.g.:"
    echo "       sbatch scripts/slurm/run_inference_eval.slurm \\"
    echo "         test-data/track2/<file>.jsonl <pair> ${BASELINE_MODEL_ID} \\"
    echo "         --prompt-strategy baseline --max-new-tokens 4096"
    echo "  2) Enrich the resulting runs into the drafts above:"
    echo "       source .venv/bin/activate && python scripts/data/compute_track2_metrics.py"
    echo ""
    echo "No Stage 6 jobs were submitted." >&2
  } >&2
  exit 1
fi

for tuple in "${TEST_TUPLES[@]}"; do
  read -r year pair mode input_jsonl draft_jsonl <<< "${tuple}"
  jid=$(sbatch --parsable \
    --dependency="${STAGE6_DEPS}" \
    --export=ALL,WANDB_PROJECT=nlp2-26,WANDB_RUN_GROUP=ape-infer-${pair}-${year}-${mode},CODECARBON_PROJECT_NAME=nlp2-26,CODECARBON_COUNTRY_ISO_CODE=NLD,CODECARBON_OUTPUT_DIR=outputs/codecarbon \
    scripts/slurm/run_ape_inference.slurm \
    "${input_jsonl}" \
    "${pair}" \
    "${draft_jsonl}" \
    "${ADAPTER_DIR}")
  echo "  infer: year=${year} pair=${pair} mode=${mode} jid=${jid}"
done

echo ""
echo "Pipeline submitted. Monitor with: squeue -u \$USER"
echo "After inference completes, run:"
echo "  source .venv/bin/activate && python scripts/data/compute_track2_metrics.py"
