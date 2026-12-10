import json
from pathlib import Path
from string import ascii_uppercase

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SPLIT = "test"
LIMIT = None

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "letter_format"
BYTES_PER_MIB = 1024**2

# Runs a model on the ARC-easy dataset
def run_baseline(tokenizer, choice_token_ids, problems, split, weight_bits, device, *, limited):
    # Identify which model is running for the results file
    run_name = "base_4bit" if weight_bits == 4 else "base"
    print(f"Running ARC-Easy {split} in {weight_bits}-bit precision")

    # Sets the options for ???
    model_options = {"dtype": torch.bfloat16, "device_map": {"": device}}
    # Enable the quantization options if running 4 bit precision
    if weight_bits == 4:
        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # Start CUDA so PyTorch can track memory on the GPU
    torch.cuda.init()
    # Clear cached GPU memory and reset the peak before loading the model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    # Load and store the model
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_options).eval()

    # Questions results + correct counter
    results = []
    correct = 0

    # Switch to inference mode (Do not save gradients)
    with torch.inference_mode():
        # Loop through problems in dataset
        for problem in problems:
            choices = problem["choices"]
            labels = choices["label"]

            # Combine letter option (A, B , C) with written answer choice
            option_lines = [
                f"{letter}. {choice}"
                for letter, choice in zip(ascii_uppercase, choices["text"])
            ]
            options = "\n".join(option_lines)

            # Build the prompt by combining the question, choices, and a "Answer:"
            prompt = f"Question: {problem['question']}\n{options}\nAnswer:"
            # Tokenize the prompt into pytorch tensors and move them onto the GPU
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            # Runs a forward pass. Save logits (Raw score for next token)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            # Store the models scores for each score
            choice_scores = logits[0, -1, choice_token_ids[:len(labels)]]
            # Get the highest score, turn back into a int from a tensor with .item(), save that letter
            pred = labels[choice_scores.argmax().item()]
            # Save the answer
            correct_answer = problem["answerKey"]
            # Add 1 to correct if True and append to results
            correct += pred == correct_answer
            results.append({
                "id": problem["id"],
                "question": problem["question"],
                "choices": choices,
                "pred": pred,
                "correct_answer": correct_answer,
                "correct": pred == correct_answer,
            })

    # Wait for GPU work to finish before reading stats
    torch.cuda.synchronize(device)
    # Get peak memory allocation for tensors and reserved memory and convert to MiB
    peak_allocated = torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB
    peak_reserved = torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB
    accuracy = correct / len(problems)
    summary = {
        "run": run_name,
        "model": MODEL_NAME,
        "split": split,
        "weight_bits": weight_bits,
        "compute_dtype": "bfloat16",
        "correct": correct,
        "total": len(problems),
        "accuracy": accuracy,
        "gpu_name": torch.cuda.get_device_name(device),
        "peak_gpu_memory_allocated_mib": peak_allocated,
        "peak_gpu_memory_reserved_mib": peak_reserved,
    }

    # Write the file and print the results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_name = f"arc_easy_{run_name}_{split}"
    if limited:
        output_name += f"_first_{len(problems)}"
    with (RESULTS_DIR / f"{output_name}.jsonl").open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    with (RESULTS_DIR / f"{output_name}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(f"Accuracy: {correct}/{len(problems)} = {accuracy:.3f}")
    print(f"Peak GPU memory: {peak_allocated:.1f} MiB allocated, {peak_reserved:.1f} MiB reserved")

# Set device to first GPU, load dataset, parse/tokenize questions, run both 16 and 4 bit precision models
def main():
    if SPLIT not in ("test", "validation"):
        raise ValueError('SPLIT must be "test" or "validation"')
    if LIMIT is not None and (type(LIMIT) is not int or LIMIT < 1):
        raise ValueError("LIMIT must be None or a positive integer")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run both precisions and record GPU memory")

    device = torch.device("cuda:0")
    problems = load_dataset("allenai/ai2_arc", "ARC-Easy", split=SPLIT)
    if LIMIT is not None:
        problems = problems.select(range(min(LIMIT, len(problems))))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    max_choices = max(len(choices["label"]) for choices in problems["choices"])
    choice_token_ids = []
    for letter in ascii_uppercase[:max_choices]:
        token_ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Expected the answer choice {letter} to use one token")
        choice_token_ids.append(token_ids[0])

    for weight_bits in (16, 4):
        run_baseline(
            tokenizer, choice_token_ids, problems, SPLIT, weight_bits, device,
            limited=LIMIT is not None,
        )


if __name__ == "__main__":
    main()
