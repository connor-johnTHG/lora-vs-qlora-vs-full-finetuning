import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to a file instead of opening a window (we're on a remote machine)
import matplotlib.pyplot as plt

# ----- Where each baseline's results live -----
# GSM8K comes from our own script; the other three come from lm-eval.
GSM8K_FILES = {"base": "results/gsm8k/base/gsm8k_base_test_summary.json",
               "base_4bit": "results/gsm8k/base/gsm8k_base_4bit_test_summary.json"}
LM_EVAL_FOLDERS = {"base": "results/lm_eval/base", "base_4bit": "results/lm_eval/base_4bit"}
FIGURE_PATH = Path("results/figures/baseline_lm_eval_figure.png")

# Each benchmark: (chart label, lm-eval task name, which lm-eval score we use, random-guessing accuracy)
# acc_norm adjusts for answer length (standard for HellaSwag and ARC); WinoGrande only has acc.
BENCHMARKS = [
    ("GSM8K", None, None, None),                        # open-ended, so random guessing is ~0%
    ("ARC-Easy", "arc_easy", "acc_norm,none", 0.25),    # 4 choices
    ("HellaSwag", "hellaswag", "acc_norm,none", 0.25),  # 4 choices
    ("WinoGrande", "winogrande", "acc,none", 0.50),     # 2 choices
]
RUNS = [("base", "Normal (bf16)", "#257de0"), ("base_4bit", "4-bit (NF4)", "#f47230")]

# ----- Read every results file -----
scores = {}
for run, _, _ in RUNS:
    with open(GSM8K_FILES[run]) as f:
        scores[("GSM8K", run)] = json.load(f)["accuracy"]
    # lm-eval may save its file in a subfolder with a timestamp in the name, so search for it
    lm_eval_file = sorted(glob.glob(f"{LM_EVAL_FOLDERS[run]}/**/*.json", recursive=True))[-1]
    with open(lm_eval_file) as f:
        lm_results = json.load(f)["results"]
    for label, task, metric, _ in BENCHMARKS[1:]:
        scores[(label, run)] = lm_results[task][metric]

# ----- Print a table (copy this into the report) -----
print(f"{'Benchmark':<12}{'Normal':>10}{'4-bit':>10}{'Change':>10}")
for label, _, _, _ in BENCHMARKS:
    normal, quant = scores[(label, "base")], scores[(label, "base_4bit")]
    print(f"{label:<12}{normal:>10.1%}{quant:>10.1%}{(quant - normal) * 100:>+9.1f}pt")

# ----- Grouped bar chart -----
fig, ax = plt.subplots(figsize=(7, 4.6))
bar_width = 0.36
for i, (label, _, _, chance) in enumerate(BENCHMARKS):
    for j, (run, run_label, color) in enumerate(RUNS):
        x = i + (j - 0.5) * (bar_width + 0.02)
        value = scores[(label, run)] * 100
        ax.bar(x, value, width=bar_width, color=color, label=run_label if i == 0 else None)
        ax.text(x, value + 1, f"{value:.1f}", ha="center", va="bottom", fontsize=8, color="#333333")
    # dashed line showing what random guessing would score
    if chance is not None:
        ax.plot([i - 0.42, i + 0.42], [chance * 100] * 2, linestyle="--", color="#555555",
                linewidth=1.2, zorder=3, label="Random guessing" if label == "ARC-Easy" else None)

# What each benchmark measures, shown under its name
DESCRIPTIONS = {
    "GSM8K": "Math word\nproblems",
    "ARC-Easy": "Science facts",
    "HellaSwag": "Commonsense\nsentence endings",
    "WinoGrande": "Everyday language\nunderstanding",
}
ax.set_xticks(range(len(BENCHMARKS)))
ax.set_xticklabels([f"{b[0]}\n{DESCRIPTIONS[b[0]]}" for b in BENCHMARKS], fontsize=9)
for tick in ax.get_xticklabels():
    tick.set_linespacing(1.4)

# GSM8K measures learning, the other three measure forgetting
ax.text(0, -0.36, "Learning (what we train on)", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=9, fontweight="bold", color="#333333")
ax.text(2, -0.36, "Forgetting (general ability we want to keep)", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=9, fontweight="bold", color="#333333")

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Qwen2.5-0.5B before fine-tuning: normal vs. 4-bit", fontsize=11)
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)

plt.tight_layout()
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURE_PATH, dpi=200)
print(f"\nSaved {FIGURE_PATH}")
