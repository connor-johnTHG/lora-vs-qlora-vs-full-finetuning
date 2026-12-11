"""
run_lm_eval_model.py - measures forgetting: scores a trained model on
ARC-Easy, HellaSwag and WinoGrande with lm-eval. Run from the repo's top folder:

    python scripts/run_lm_eval_model.py

Takes roughly 15-30 minutes per model. Use the same settings as the base-model
runs so the "before" and "after" numbers are comparable.
"""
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
RUN_NAME = "lora_r16_lr2.5e-05"     # use the exact training run name
TASKS = ["arc_easy", "hellaswag", "winogrande"]
BATCH_SIZE = 16                     # lower this if you run out of GPU memory

OUT_DIR = f"results/lm_eval/{RUN_NAME}"
if os.path.exists(f"{OUT_DIR}/results.json"):
    raise SystemExit(f"{OUT_DIR}/results.json already exists. Change RUN_NAME or rename the old results.")

# ----- 1. Load the model (same way as eval_gsm8k.py) -----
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

# ----- 2. Score the three benchmarks -----
# lm-eval picks the answer choice the model rates most likely, so there is no answer format to get wrong
lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=BATCH_SIZE)
output = simple_evaluate(model=lm, tasks=TASKS)

# ----- 3. Print and save -----
scores = output["results"]
print(f"\n{RUN_NAME}")
print(f"  ARC-Easy   (acc_norm): {scores['arc_easy']['acc_norm,none']:.3f}")
print(f"  HellaSwag  (acc_norm): {scores['hellaswag']['acc_norm,none']:.3f}")
print(f"  WinoGrande (acc):      {scores['winogrande']['acc,none']:.3f}")

os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/results.json", "w") as f:
    json.dump({"run": RUN_NAME, "model_path": MODEL_PATH, "adapter": ADAPTER, "load_4bit": LOAD_4BIT,
               "results": scores, "n-samples": output.get("n-samples")}, f, indent=2, default=str)
print(f"Saved {OUT_DIR}/results.json")