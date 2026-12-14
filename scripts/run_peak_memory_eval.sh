#!/usr/bin/env bash
# Run from the experiment directory containing splits/, checkpoints/, and results/training/.
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
base_model=Qwen/Qwen2.5-0.5B
lora=lora_r16_lr2.5e-05
full=full_r16_lr2.5e-06

test -s "checkpoints/$lora/adapter_config.json"
test -s "checkpoints/$full/config.json"
test -s "results/training/$lora.json"
test -s "results/training/$full.json"

python -u "$script_dir/eval_gsm8k.py" --split test --method lora --run-name "$lora" \
    --model-path "$base_model" --adapter "checkpoints/$lora"
python -u "$script_dir/eval_gsm8k.py" --split test --method full --run-name "$full" \
    --model-path "checkpoints/$full" --adapter ''

for task in arc_easy hellaswag winogrande; do
    python -u "$script_dir/run_lm_eval_model.py" --task "$task" --run-name "$lora" \
        --model-path "$base_model" --adapter "checkpoints/$lora"
    python -u "$script_dir/run_lm_eval_model.py" --task "$task" --run-name "$full" \
        --model-path "checkpoints/$full"
done

python -u "$script_dir/make_benchmark_memory_figure.py"
