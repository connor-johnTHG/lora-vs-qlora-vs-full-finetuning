"""
run_lm_eval_model.py - measures forgetting: scores a trained model on
ARC-Easy, HellaSwag and WinoGrande with lm-eval. Run from the repo's top folder:

    python scripts/run_lm_eval_model.py --run-name my_run --task arc_easy

Run one task per process so each benchmark has an independent GPU memory peak.
Use the same benchmark settings as the base-model runs when comparing scores.
"""
import argparse
import json
import os

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ----- Settings: change these for each run -----
MODEL_PATH = "Qwen/Qwen2.5-0.5B"   # base model, or a full fine-tuning checkpoint folder
ADAPTER = None                      # LoRA/QLoRA adapter folder, e.g. "checkpoints/lora_r16_lr2.5e-05"
LOAD_4BIT = False                   # True for QLoRA (loads the base model in 4-bit, like training)
TASKS = ["arc_easy", "hellaswag", "winogrande"]
BATCH_SIZE = 16                     # lower this if you run out of GPU memory

parser = argparse.ArgumentParser()
parser.add_argument("--model-path", default=MODEL_PATH)
parser.add_argument("--adapter", default=ADAPTER)
parser.add_argument("--load-4bit", action="store_true", default=LOAD_4BIT)
parser.add_argument("--run-name", required=True)
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
args = parser.parse_args()
MODEL_PATH, ADAPTER, LOAD_4BIT = args.model_path, args.adapter, args.load_4bit
RUN_NAME, TASK, BATCH_SIZE = args.run_name, args.task, args.batch_size

OUT_DIR = f"results/lm_eval/{RUN_NAME}"
output_path = f"{OUT_DIR}/{TASK}.json"
if os.path.exists(output_path):
    raise SystemExit(f"{output_path} already exists. Change the run name to keep both results.")

# ----- 1. Load the model (same way as eval_gsm8k.py) -----
torch.cuda.init()
torch.cuda.reset_peak_memory_stats()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if LOAD_4BIT:
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=quant, device_map="cuda")
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")

if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER)
    if not LOAD_4BIT:
        model = model.merge_and_unload()   # fold B x A into the weights (same answers, faster)
model.eval()

# ----- 2. Score the requested benchmark -----
# lm-eval picks the answer choice the model rates most likely, so there is no answer format to get wrong
lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=BATCH_SIZE)
output = simple_evaluate(model=lm, tasks=[TASK])
torch.cuda.synchronize()
peak_gib = torch.cuda.max_memory_allocated() / 1024**3

# ----- 3. Print and save -----
scores = output["results"]
print(f"\n{RUN_NAME}")
metric = "acc,none" if TASK == "winogrande" else "acc_norm,none"
print(f"  {TASK} ({metric}): {scores[TASK][metric]:.3f}")
print(f"  Peak GPU memory allocated: {peak_gib:.3f} GiB")

os.makedirs(OUT_DIR, exist_ok=True)
with open(output_path, "w") as f:
    json.dump({"run": RUN_NAME, "model_path": MODEL_PATH, "adapter": ADAPTER, "load_4bit": LOAD_4BIT,
               "batch_size": BATCH_SIZE, "gpu_name": torch.cuda.get_device_name(),
               "peak_gpu_memory_allocated_gib": peak_gib,
               "results": scores, "n-samples": output.get("n-samples")}, f, indent=2, default=str)
print(f"Saved {output_path}")
