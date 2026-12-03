import json
import os
from datasets import load_dataset

SEED = 42

gsm8k = load_dataset("openai/gsm8k", "main")

# Shuffle the official training set once, then split it
shuffled = gsm8k["train"].shuffle(seed=SEED)
val = shuffled.select(range(500))
train = shuffled.select(range(500, 2500))
test = gsm8k["test"]

# Save each split so every method trains and evaluates on the same problems
os.makedirs("splits", exist_ok=True)
for name, split in [("train", train), ("val", val), ("test", test)]:
    with open(f"splits/{name}.jsonl", "w") as f:
        for example in split:
            f.write(json.dumps({"question": example["question"], "answer": example["answer"]}) + "\n")
    print(f"{name}: {len(split)} problems")

# Sanity check: no problem should appear in more than one split
train_q = set(train["question"])
val_q = set(val["question"])
test_q = set(test["question"])
print("train/val overlap:", len(train_q & val_q))
print("train/test overlap:", len(train_q & test_q))
print("val/test overlap:", len(val_q & test_q))