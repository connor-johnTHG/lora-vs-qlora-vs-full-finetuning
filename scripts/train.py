"""
train.py - fine-tunes Qwen2.5-0.5B on GSM8K training problems
with full fine-tuning, LoRA, or QLoRA. Run from the repo's top folder:

    python scripts/train.py
"""
import json
import os
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup


# ----- Settings: change these for each run -----
METHOD = "lora"          # "full", "lora", or "qlora"
LEARNING_RATE = 1e-5     # our best on val: LoRA 2.5e-5, QLoRA 1e-4, full fine-tuning 2.5e-6
EPOCHS = 2
TRAIN_FILE = "splits/train.jsonl"   # 2,000 problems. Use "splits/train_full.jsonl" (~6,973) for the data-size check
MAX_STEPS = None        # set to e.g. 100 for a quick pilot run (None = train for all EPOCHS)

# Kept the same for all three methods so the comparison is fair
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
BATCH_SIZE = 4           # problems per step on the GPU
GRAD_ACCUM = 4           # add up 4 steps before updating -> effective batch size of 16
MAX_LENGTH = 384         # longest problem + solution we keep, in tokens
LORA_RANK = 16
LORA_ALPHA = 32
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

RUN_NAME = (f"{METHOD}_r{LORA_RANK}_lr{LEARNING_RATE}"
            + ("_alldata" if TRAIN_FILE != "splits/train.jsonl" else "")  # keeps all-data runs separate
            + ("_pilot" if MAX_STEPS else ""))

# Stop before training if this run name was already used, so nothing gets overwritten
if os.path.exists(f"checkpoints/{RUN_NAME}") or os.path.exists(f"results/training/{RUN_NAME}.json"):
    raise SystemExit(f"'{RUN_NAME}' already exists. Change the settings or rename the old run first.")


# ----- 1. Load the model for the chosen method -----
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if METHOD == "full":
    # Every weight is trained. Weights are kept in float32 so small updates aren't lost to rounding;
    # the math still runs in bfloat16 (see torch.autocast below).
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to("cuda")
else:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if METHOD == "qlora":
        # Same 4-bit settings as our 4-bit baseline (NF4, bfloat16 compute, no double quantization)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=quant, device_map="cuda")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to("cuda")
    # Freeze the model and add small A/B adapter matrices to every linear layer
    # (the QLoRA paper found adapters on all layers were needed to match full fine-tuning)
    lora_config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    # Keep the trainable adapters in float32 so their small updates aren't lost to rounding
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

# Recompute some values during the backward pass instead of storing them: saves memory, costs some speed.
# Used for all three methods so their memory and speed are measured the same way.
model.gradient_checkpointing_enable()
if METHOD != "full":
    model.enable_input_require_grads()
model.config.use_cache = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"{METHOD}: training {trainable:,} of {total:,} parameters ({100 * trainable / total:.2f}%)")

# ----- 2. Turn each problem into training text -----
def strip_calculator_notes(solution):
    # GSM8K solutions contain calculator notes like <<48/2=24>>; remove them so the model learns plain math
    return re.sub(r"<<[^>]*>>", "", solution)

examples = []
for line in open(TRAIN_FILE):
    p = json.loads(line)
    prompt = f"Question: {p['question']}\nAnswer:"            # same prompt format as our evaluation
    answer = " " + strip_calculator_notes(p["answer"]) + tokenizer.eos_token  # end token teaches it to stop
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:MAX_LENGTH]
    # Only learn from the answer: -100 tells PyTorch to ignore the question tokens in the loss
    labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LENGTH]
    examples.append((input_ids, labels))

def make_batch(batch):
    # Pad every example in the batch to the same length
    longest = max(len(ids) for ids, _ in batch)
    input_ids, labels, attention = [], [], []
    for ids, labs in batch:
        pad = longest - len(ids)
        input_ids.append(ids + [tokenizer.pad_token_id] * pad)
        labels.append(labs + [-100] * pad)
        attention.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids).to("cuda"), torch.tensor(labels).to("cuda"),
            torch.tensor(attention).to("cuda"))

# ----- 3. Train -----
steps_per_epoch = len(examples) // (BATCH_SIZE * GRAD_ACCUM)
total_steps = min(MAX_STEPS or float("inf"), steps_per_epoch * EPOCHS)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=0.0)
# Warm up the learning rate over the first 3% of steps, then lower it gradually to 0
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.03 * total_steps), total_steps)

torch.cuda.reset_peak_memory_stats()
model.train()
start = time.time()
step = 0
losses = []
done = False
for epoch in range(EPOCHS):
    random.shuffle(examples)
    for i in range(0, steps_per_epoch * BATCH_SIZE * GRAD_ACCUM, BATCH_SIZE):
        input_ids, labels, attention = make_batch(examples[i:i + BATCH_SIZE])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=input_ids, attention_mask=attention, labels=labels).loss
        (loss / GRAD_ACCUM).backward()
        losses.append(loss.item())

        # Every GRAD_ACCUM small batches, take one optimizer step
        if (i // BATCH_SIZE + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 10 == 0:
                recent = sum(losses[-GRAD_ACCUM * 10:]) / len(losses[-GRAD_ACCUM * 10:])
                print(f"step {step}/{total_steps}  loss {recent:.3f}  "
                      f"{(time.time() - start) / 60:.1f} min")
            if step >= total_steps:
                done = True
                break
    if done:
        break

train_minutes = (time.time() - start) / 60
peak_gb = torch.cuda.max_memory_allocated() / 1024**3
print(f"\nDone: {step} steps in {train_minutes:.1f} min, peak GPU memory {peak_gb:.2f} GB")

# ----- 4. Save the model and a training summary -----
os.makedirs("checkpoints", exist_ok=True)
save_path = f"checkpoints/{RUN_NAME}"
if METHOD == "full":
    model.to(torch.bfloat16).save_pretrained(save_path)   # save in bfloat16 to halve the file size
    tokenizer.save_pretrained(save_path)
else:
    model.save_pretrained(save_path)                      # saves only the small adapter files
print(f"Saved model to {save_path}")

os.makedirs("results/training", exist_ok=True)
with open(f"results/training/{RUN_NAME}.json", "w") as f:
    json.dump({"method": METHOD, "run": RUN_NAME, "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
               "train_file": TRAIN_FILE, "train_examples": len(examples),
               "steps": step, "effective_batch_size": BATCH_SIZE * GRAD_ACCUM,
               "trainable_params": trainable, "total_params": total,
               "first_loss": sum(losses[:GRAD_ACCUM * 10]) / len(losses[:GRAD_ACCUM * 10]),
               "final_loss": sum(losses[-GRAD_ACCUM * 10:]) / len(losses[-GRAD_ACCUM * 10:]),
               "train_minutes": train_minutes, "peak_gpu_memory_gb": peak_gb}, f, indent=2)