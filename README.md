# LoRA vs. QLoRA vs. Full Fine-Tuning on Math

Cam Petrey and Connor Johnson, CS 445

## What this project is

We're comparing full fine-tuning, LoRA, and QLoRA on the same math word problems from GSM8K. We want to see how much each method improves the model at math, how much of its performance it keeps on other tasks, and how much GPU memory it takes to train.

The idea comes from Biderman et al. (2024), who found that LoRA improved less on the training domain than full fine-tuning but held up better on other tasks. We want to see if that holds for a smaller model and where QLoRA fits in. [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)

Right now, we can run the base `Qwen/Qwen2.5-0.5B` model on GSM8K, ARC-Easy, HellaSwag, and WinoGrande. Those scores give us something to compare against once we fine-tune it.

## Set up on the GPU server

From the project folder on the server, make a virtual environment so the scripts and pip use the same Python. Use `nvidia-smi` to check which GPU and NVIDIA driver the server gives you.

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
```

With the environment active, install PyTorch using the Linux, Pip, and CUDA options in the official selector. Pick a CUDA build supported by the server's NVIDIA driver. Then install the rest of the project packages. [PyTorch install selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
python -c 'import torch; print("PyTorch CUDA build:", torch.version.cuda); print("GPU available:", torch.cuda.is_available())'
```

Run the check where you'll run the model. It should print `GPU available: True`. If the CUDA build prints `None`, check that you picked a CUDA build of PyTorch. If a CUDA version prints but GPU availability is `False`, run `nvidia-smi` there to check whether the session can see the GPU. Run `source .venv/bin/activate` again when you open a new shell or start a GPU job.

## Run the base model

```bash
python scripts/eval_gsm8k.py
python arc-easy_run_on_bare_model.py
python hellaswag_run_on_bare_model.py
python winogrande_run_on_bare_model.py
```

- **GSM8K** grades the final number in the model's answer. For the 16-bit baseline, set `MODEL_PATH = "Qwen/Qwen2.5-0.5B"`, `METHOD = "base"`, `SPLIT = "test"`, and `RUN_NAME = "base"` in `scripts/eval_gsm8k.py`. For the 4-bit baseline, also set `LOAD_4BIT = True` and `RUN_NAME = "base_4bit"`. For fine-tuned runs, set `METHOD` to the matching results folder.
- **ARC-Easy** uses its test split and asks the model to choose an answer to a science question.
- **HellaSwag** and **WinoGrande** use their labeled validation splits. HellaSwag asks the model to pick the best ending, and WinoGrande asks it to pick what fills a blank.

ARC-Easy, HellaSwag, and WinoGrande each run in both 16-bit and 4-bit. All four scripts save one prediction per line in a `.jsonl` file and an accuracy summary in a `_summary.json` file under `results/`. The three multiple-choice scripts also record peak GPU memory in their summaries.

Set `LIMIT = 10` at the top of a script for a quick check. For a limited GSM8K run, also give `RUN_NAME` a new value like `"base_smoke"` so it saves to a different file from the full run.

To look at the datasets before running the model, use `python explore_data.py`. To rebuild the GSM8K splits, use `python prepare_data.py`.

## Results

- [Figures](results/figures/) — baseline comparisons, learning-rate sweep, and training cost plots.
- GSM8K — predictions and accuracy summaries for the [base model](results/gsm8k/base/), [full fine-tuning](results/gsm8k/full/), [QLoRA](results/gsm8k/qlora/), and [LoRA](results/gsm8k/lora/). Filenames include the split.
- [lm-eval](results/lm_eval/) — ARC-Easy, HellaSwag, and WinoGrande scores grouped by model run.
- [Letter-format evaluations](results/letter_format/) — multiple-choice predictions and summaries.
- [Training logs](results/training/) — run settings, loss, runtime, and GPU memory.


## How we used AI

We used ai as a coding and explanation assistant throughout the project.

- **Code:** help writing and debugging the training, evaluation, and plotting scripts (for example `train.py`, `scripts/eval_gsm8k.py`, the lm-eval runner, and the figure scripts), including fixing errors.
- **Explanations:** help understanding LoRA, QLoRA, NF4 quantization, and evaluation metrics further.
- **Poster and presentation:** suggestions on poster layout.

The experiments, training runs, hyperparameter choices, and conclusions are our own. We ran every experiment ourselves on the lab GPU, and all numbers come from our saved results.
