#!/bin/bash
# Runs WinoGrande, HellaSwag and ARC-Easy with lm-eval on both baselines.
# lm-eval scores each answer option by how likely the model finds it,
# instead of asking the model to pick a letter.
# Run from the repo's top folder: bash scripts/run_lm_eval_baselines.sh

# Normal model (bfloat16)
python -m lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=bfloat16 \
  --tasks winogrande,hellaswag,arc_easy --batch_size 16 \
  --output_path results/lm_eval_base

# 4-bit model (NF4). Newer transformers versions don't accept 4-bit options
# on the lm-eval command line, so this script loads the model in Python first.
python scripts/run_lm_eval_4bit.py
