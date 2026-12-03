import json
import matplotlib
matplotlib.use("Agg")  # save to a file instead of opening a window (we're on a remote machine)
import matplotlib.pyplot as plt

# Each benchmark: (label for the chart, start of its results file names, split used, random-guessing accuracy)
BENCHMARKS = [
    ("GSM8K", "gsm8k", "test", None),                 # no choices to guess from
    ("ARC-Easy", "arc_easy", "test", 0.25),           # 4 choices
    ("HellaSwag", "hellaswag", "validation", 0.25),   # 4 choices
    ("WinoGrande", "winogrande", "validation", 0.50), # 2 choices
]
RUNS = [("base", "Normal (bf16)", "#257de0"), ("base_4bit", "4-bit (NF4)", "#f47230")]

# ----- Read every summary file -----
scores = {}
for _, prefix, split, _ in BENCHMARKS:
    for run, _, _ in RUNS:
        with open(f"results/{prefix}_{run}_{split}_summary.json") as f:
            scores[(prefix, run)] = json.load(f)["accuracy"]

# ----- Print a table (copy this into the report) -----
print(f"{'Benchmark':<12}{'Normal':>10}{'4-bit':>10}{'Change':>10}")
for label, prefix, _, _ in BENCHMARKS:
    normal, quant = scores[(prefix, "base")], scores[(prefix, "base_4bit")]
    print(f"{label:<12}{normal:>10.1%}{quant:>10.1%}{(quant - normal) * 100:>+9.1f}pt")

# ----- Grouped bar chart -----
fig, ax = plt.subplots(figsize=(7, 4.6))
bar_width = 0.36
for i, (label, prefix, _, chance) in enumerate(BENCHMARKS):
    for j, (run, run_label, color) in enumerate(RUNS):
        x = i + (j - 0.5) * (bar_width + 0.02)
        value = scores[(prefix, run)] * 100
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
plt.savefig("results/baseline_figure.png", dpi=200)
print("\nSaved results/baseline_figure.png")