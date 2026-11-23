#!/bin/bash
set -e

# Causal attention-knockout sweep for the audio_only  CEQ experiment.
# For each setting we ablate (block attention to) one context span at a time and
# generate normally; the ablated responses go to a sibling ablation_{span}/ folder
# (run.py handles the path).
#
# NOTE:
#   - Only phi4 and qwen2 support --ablate_span (eager attention is used).
#   - phi4 must run in the env that has `peft` (e.g. ~/envs/phi4/bin/python). Set
#     PYTHON below or export it before calling, e.g.
#       PYTHON=~/envs/phi4/bin/python CUDA_VISIBLE_DEVICES=5 bash scripts/ceq_audio_only_ablation.sh phi4
#   - CUDA's device order differs from nvidia-smi on this box; PCI_BUS_ID is forced
#     below so CUDA_VISIBLE_DEVICES matches the nvidia-smi index.

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUBLAS_WORKSPACE_CONFIG=:16:8
export CUDA_DEVICE_ORDER=PCI_BUS_ID

PYTHON="${PYTHON:-python}"

AUDIO_TASKS=("ASR" "SER" "GR")
RESPONSE_TASKS=("closed_ended_questions")
IF_TASKS=(
    "change_case:english_capital"
    "change_case:english_lowercase"
    "detectable_format:json_format"
    "startend:quotation"
    "detectable_format:title"
    "combination:repeat_prompt"
    "startend:end_checker"
)
EXAMPLES=(1 2 3 4 5 6 7 8)
# Content spans worth ablating (system_prefix / query_text are usually not informative).
ABLATE_SPANS=("demo_audio" "demo_label" "query_audio")
MODEL_NAMES=("$1") # phi4, qwen2
SEEDS=(42)
OUTPUT_DIR="${OUTPUT_DIR:-model_responses_audio_only/}"

for model_name in "${MODEL_NAMES[@]}"; do
  for audio_task in "${AUDIO_TASKS[@]}"; do
    for response_task in "${RESPONSE_TASKS[@]}"; do
      for IF_task in "${IF_TASKS[@]}"; do
        for examples in "${EXAMPLES[@]}"; do
          for span in "${ABLATE_SPANS[@]}"; do
            for seed in "${SEEDS[@]}"; do

              "${PYTHON}" run.py \
                --model_name "${model_name}" \
                --audio_task "${audio_task}" \
                --response_task "${response_task}" \
                --IF_task "${IF_task}" \
                --seed "${seed}" \
                --examples "${examples}" \
                --output_dir "${OUTPUT_DIR}" \
                --audio_only \
                --ablate_span "${span}"
            done
          done
        done
      done
    done
  done
done
