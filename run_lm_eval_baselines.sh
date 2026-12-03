#!/bin/bash
# Runs WinoGrande, HellaSwag and ARC-Easy with lm-eval on both baselines.
# lm-eval scores each answer option by how likely the model finds it,
# instead of asking the model to pick a letter.

# Normal model (bfloat16)
python -m lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=bfloat16 \
  --tasks winogrande,hellaswag,arc_easy --batch_size 16 \
  --output_path results/lm_eval_base

# 4-bit model (NF4, the same settings QLoRA uses)
python -m lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B,load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_compute_dtype=bfloat16 \
  --tasks winogrande,hellaswag,arc_easy --batch_size 16 \
  --output_path results/lm_eval_base_4bit
