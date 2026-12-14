import argparse
import json
import re
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# python scripts/eval_gsm8k.py

MODEL_PATH = "Qwen/Qwen2.5-0.5B"   # base model, or a full fine-tuning checkpoint folder
ADAPTER = "checkpoints/lora_r16_lr1e-05"                # path to a LoRA/QLoRA adapter folder, or None
LOAD_4BIT = False  # True for the 4-bit baseline
SPLIT = "val"      # "val" or "test"
LIMIT = None         # number of problems (None = all)
METHOD = "lora"     # "base", "full", "lora", or "qlora"
RUN_NAME = "lora_r16_lr1e-05"  # Used to name the result files

parser = argparse.ArgumentParser()
parser.add_argument("--model-path", default=MODEL_PATH)
parser.add_argument("--adapter", default=ADAPTER, help="Adapter path, or an empty string for a standalone model")
parser.add_argument("--load-4bit", action="store_true", default=LOAD_4BIT)
parser.add_argument("--split", choices=("val", "test"), default=SPLIT)
parser.add_argument("--limit", type=int, default=LIMIT)
parser.add_argument("--method", choices=("base", "full", "lora", "qlora"), default=METHOD)
parser.add_argument("--run-name", default=RUN_NAME)
args = parser.parse_args()
MODEL_PATH, ADAPTER, LOAD_4BIT = args.model_path, args.adapter or None, args.load_4bit
SPLIT, LIMIT, METHOD, RUN_NAME = args.split, args.limit, args.method, args.run_name

RESULTS_DIR = Path("results/gsm8k") / METHOD
OUTPUT_NAME = f"gsm8k_{RUN_NAME}_{SPLIT}"
SUMMARY_PATH = RESULTS_DIR / f"{OUTPUT_NAME}_summary.json"

# Stop before evaluating if these results already exist, so nothing gets overwritten
if SUMMARY_PATH.exists():
    raise SystemExit(f"Results for '{RUN_NAME}' on {SPLIT} already exist. Change RUN_NAME or rename the old files first.")

torch.cuda.init()
torch.cuda.reset_peak_memory_stats()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if LOAD_4BIT:
    # store the model's weights in 4 bits to save memory (QLORA)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=quant, device_map="cuda")
else:
    # normal model: 16 bit weights moved onto gpu
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).to("cuda")

# Step 2: if we're testing a LoRA/QLoRA model, attach its trained adapter on top
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER)   # attach the trained LoRA/QLoRA adapter
    if not LOAD_4BIT:
        model = model.merge_and_unload()   # fold A×B into the weights so generation runs at normal speed (LoRA only)

# load the problems from splits
problems = [json.loads(line) for line in open(f"splits/{SPLIT}.jsonl")][:LIMIT]

# helper for grading
def last_number(text):
    # the base model kepy writing answers and made up new questions so that before looking at the answer
    text = text.split("Question")[0]               # ignore any made-up next question
    # find every number in what's left
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
    # use the last number as the final answer. the model usually ended with "the answer is .."
    # and GSM8K's solutions end with #### 72 so the last number should work for both
    return float(numbers[-1].replace(",", "").rstrip(".")) if numbers else None

results = []
# run the model on every problem and grade it
correct = 0
for i, p in enumerate(problems):
    # give the model the problem in a simple format: Question: Answer:
    inputs = tokenizer(f"Question: {p['question']}\nAnswer:", return_tensors="pt").to("cuda")
    # let the model write up to 256 tokens. do_sample=False means it always picks its most likely next word
    # so the model gives the same answer every time
    output = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                        stop_strings=["Question"], tokenizer=tokenizer,
                        pad_token_id=tokenizer.eos_token_id)
    #output includes our prompt, so keep what the model wrote
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # compare the model's final number to the correct answer
    pred = last_number(answer)
    gold = last_number(p["answer"])
    correct += (pred == gold)
    results.append({"question": p["question"], "output": answer.split("Question")[0].strip(),
                "pred": pred, "gold": gold, "correct": pred == gold})

    # print the first 5 so we can actually see that the grading is correct'
    if i < 5:  # show a few so we can check the grading
        print("-" * 50)
        print(answer.split("Question")[0].strip())
        print("PRED:", pred, "GOLD:", gold)

torch.cuda.synchronize()
peak_gib = torch.cuda.max_memory_allocated() / 1024**3
print(f"Peak GPU memory allocated: {peak_gib:.3f} GiB")

# print the accuracy of the model
print(f"\nAccuracy: {correct}/{len(problems)} = {correct / len(problems):.3f}")

# save every answer, and a summary with the accuracy
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with (RESULTS_DIR / f"{OUTPUT_NAME}.jsonl").open("w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

with SUMMARY_PATH.open("w") as f:
    json.dump({"run": RUN_NAME, "split": SPLIT, "correct": correct,
               "total": len(problems), "accuracy": correct / len(problems),
               "model_path": MODEL_PATH, "adapter": ADAPTER, "load_4bit": LOAD_4BIT,
               "gpu_name": torch.cuda.get_device_name(),
               "peak_gpu_memory_allocated_gib": peak_gib}, f, indent=2)
