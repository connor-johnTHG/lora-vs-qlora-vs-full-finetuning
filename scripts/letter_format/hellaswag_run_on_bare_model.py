import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# Use validation because it has the answer labels we need to calculate accuracy
SPLIT = "validation"
LIMIT = None

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "letter_format"
BYTES_PER_MIB = 1024**2
CHOICE_LETTERS = "ABCD"


# Runs the base model on the HellaSwag dataset
def run_baseline(tokenizer, choice_token_ids, problems, split, weight_bits, device, *, limited):
    # Identify which model is running for the results file
    run_name = "base_4bit" if weight_bits == 4 else "base"
    print(f"Running HellaSwag {split} in {weight_bits}-bit precision")

    # Load the model on the GPU and use bfloat16 for the regular run
    model_options = {"dtype": torch.bfloat16, "device_map": {"": device}}
    # The 4-bit run stores weights in NF4 and uses bfloat16 for the math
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
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_options).eval()

    # Save each prediction and keep a count of how many are correct
    results = []
    correct = 0

    # Switch to inference mode so PyTorch skips tracking gradients
    with torch.inference_mode():
        for problem in problems:
            context = problem["ctx"]
            endings = problem["endings"]

            # Put A through D in front of the four endings in dataset order
            option_lines = [
                f"{letter}. {ending}"
                for letter, ending in zip(CHOICE_LETTERS, endings)
            ]
            options = "\n".join(option_lines)

            # End the prompt with "Answer:" so the next token can be the choice letter
            prompt = f"Context: {context}\nWhich ending best continues the context?\n{options}\nAnswer:"
            # Turn the prompt into PyTorch tensors and move them onto the GPU
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            # Keep the final position's logits (raw scores for the next token)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            # Pull out the scores for A through D and get the index of the highest score
            choice_scores = logits[0, -1, choice_token_ids]
            pred = choice_scores.argmax().item()
            # HellaSwag stores the correct ending's index as a string from "0" to "3"
            correct_answer = int(problem["label"])
            # Both indexes use the same order as the endings list
            is_correct = pred == correct_answer
            correct += is_correct
            results.append({
                "id": problem["ind"],
                "context": context,
                "endings": endings,
                "pred": pred,
                "correct_answer": correct_answer,
                "correct": is_correct,
            })

    # Wait for GPU work to finish before reading the memory stats
    torch.cuda.synchronize(device)
    # Allocated is memory used by tensors. Reserved includes PyTorch's cached memory.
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

    # Write one prediction per line and save the totals in a separate summary file
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_name = f"hellaswag_{run_name}_{split}"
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


def main():
    if SPLIT != "validation":
        raise ValueError('Use SPLIT = "validation" for the labeled evaluation split')
    if LIMIT is not None and (type(LIMIT) is not int or LIMIT < 1):
        raise ValueError("LIMIT must be None or a positive integer")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run both precisions and record GPU memory")

    device = torch.device("cuda:0")
    problems = load_dataset("Rowan/hellaswag", split=SPLIT)
    # Set LIMIT for a quick run on just the first few examples
    if LIMIT is not None:
        problems = problems.select(range(min(LIMIT, len(problems))))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    choice_token_ids = []
    # Include the space after "Answer:" and check that each choice is one token
    for letter in CHOICE_LETTERS:
        token_ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Expected the answer choice {letter} to use one token")
        choice_token_ids.append(token_ids[0])

    # Run both precisions on the same examples so their results can be compared
    for weight_bits in (16, 4):
        run_baseline(
            tokenizer, choice_token_ids, problems, SPLIT, weight_bits, device,
            limited=LIMIT is not None,
        )


if __name__ == "__main__":
    main()
