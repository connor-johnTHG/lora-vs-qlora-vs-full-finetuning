"""
make_full_train.py - makes splits/train_full.jsonl for the data-size check:
every GSM8K training problem EXCEPT our 500 validation problems (about 6,973).
The test set stays untouched. Run from the repo's top folder:

    python scripts/make_full_train.py
"""
import json

from datasets import load_dataset

# Our existing validation problems -- these must never be trained on
val_questions = {json.loads(line)["question"] for line in open("splits/val.jsonl")}
test_questions = {json.loads(line)["question"] for line in open("splits/test.jsonl")}

gsm8k_train = load_dataset("openai/gsm8k", "main", split="train")

kept = 0
with open("splits/train_full.jsonl", "w") as f:
    for problem in gsm8k_train:
        if problem["question"] in val_questions:
            continue  # skip validation problems
        f.write(json.dumps({"question": problem["question"], "answer": problem["answer"]}) + "\n")
        kept += 1

# Double-check nothing leaked in
full_questions = {json.loads(line)["question"] for line in open("splits/train_full.jsonl")}
small_train = {json.loads(line)["question"] for line in open("splits/train.jsonl")}
print(f"GSM8K training problems: {len(gsm8k_train)}")
print(f"Saved {kept} problems to splits/train_full.jsonl")
print(f"Overlap with val:  {len(full_questions & val_questions)}  (should be 0)")
print(f"Overlap with test: {len(full_questions & test_questions)}  (should be 0)")
print(f"Our 2,000 training problems included: {len(full_questions & small_train)}  (should be 2000)")