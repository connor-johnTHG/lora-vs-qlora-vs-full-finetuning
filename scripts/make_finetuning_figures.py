"""Plot recorded fine-tuning results. Run from the repository root."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


# Bigger text so the charts stay readable when printed on the poster
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13})

RESULTS = Path("results")
GSM8K = RESULTS / "gsm8k"
FIGURES = RESULTS / "figures"
METHODS = {
    "lora": ("LoRA", "#257DE0", "o"),
    "qlora": ("QLoRA", "#1A9E77", "^"),             # green, same as the poster
    "full": ("Full fine-tuning", "#F47230", "s"),   # orange, same as the poster
}
ORIGINAL_RATES = {
    "lora": {1e-4, 2e-4, 5e-4},
    "qlora": {1e-4, 2e-4, 5e-4},
    "full": {5e-6, 1e-5, 2e-5, 5e-5},
}


def read_json(path):
    return json.loads(path.read_text())


def format_rate(rate):
    mantissa, exponent = f"{rate:.2e}".split("e")
    return f"{float(mantissa):g}e{int(exponent)}"


def load_validation_scores():
    scores = {}
    for method in METHODS:
        trials = []
        for path in (GSM8K / method).glob(f"gsm8k_{method}_*_val_summary.json"):
            row = read_json(path)
            if "_lr" not in row["run"]:
                continue  # Pilot or other run without a named learning rate.
            rate = float(row["run"].rsplit("_lr", 1)[-1])
            trials.append((rate, row["accuracy"]))
        scores[method] = sorted(trials)
    return scores


def load_training_runs():
    runs = {}
    for path in (RESULTS / "training").glob("*.json"):
        row = read_json(path)
        if not row["run"].endswith("_pilot"):
            runs[row["method"], row["learning_rate"]] = row
    return runs


def plot_validation(scores):
    fig, ax = plt.subplots(figsize=(8.3, 5.8), layout="constrained")
    base = read_json(GSM8K / "base" / "gsm8k_base_val_summary.json")["accuracy"]
    base_4bit = read_json(GSM8K / "base" / "gsm8k_base_4bit_val_summary.json")["accuracy"]
    ax.axhline(base, linestyle="--", color="#69717C", label=f"BF16 base ({base:.1%})")
    ax.axhline(base_4bit, linestyle=":", color="#69717C", label=f"4-bit base ({base_4bit:.1%})")
    has_added_trials = False
    for method, trials in scores.items():
        label, color, marker = METHODS[method]
        rates, accuracies = zip(*trials)
        original_indices = [index for index, rate in enumerate(rates) if rate in ORIGINAL_RATES[method]]
        ax.plot(rates, accuracies, color=color, marker=marker, markevery=original_indices,
                label=label, linewidth=1.6)
        added = [(rate, accuracy) for rate, accuracy in trials if rate not in ORIGINAL_RATES[method]]
        if added:
            has_added_trials = True
            added_rates, added_accuracies = zip(*added)
            ax.plot(added_rates, added_accuracies, color=color, marker=marker, linestyle="none",
                    markerfacecolor="white", markeredgewidth=1.5, zorder=3)
        for rate, accuracy in trials:
            ax.annotate(f"{accuracy:.1%}", (rate, accuracy), xytext=offset,
                        textcoords="offset points", ha="center", color="#333333", fontsize=11,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})

    # Label every learning rate we tested, turned sideways so close ones
    # (like 2e-5 and 2.5e-5) don't print on top of each other.
    all_rates = sorted({rate for trials in scores.values() for rate, _ in trials})
    ticks = all_rates
    accuracies = [base, base_4bit] + [accuracy for trials in scores.values() for _, accuracy in trials]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [format_rate(rate) for rate in ticks])
    if len(ticks) > 10:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(ticks[0] / 1.3, ticks[-1] * 1.3)
    ax.set_ylim(max(0, min(accuracies) - 0.05), max(accuracies) + 0.08)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set(xlabel="Learning rate (log scale)", ylabel="Validation accuracy",
           title="GSM8K validation by learning rate")
    methods_legend = ax.legend(frameon=False, loc="lower left" if has_added_trials else "upper left", ncols=2)
    if has_added_trials:
        ax.add_artist(methods_legend)
        trial_markers = [Line2D([], [], linestyle="none", marker="o", color="#444444",
                                markerfacecolor=face, label=label)
                         for face, label in (("#444444", "Original trial"), ("white", "Added trial"))]
        ax.legend(handles=trial_markers, frameon=False, loc="upper right", ncols=2, fontsize=9)
    ax.grid(axis="y", alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "learning_rate_sweep.png", dpi=300)
    plt.close(fig)


def plot_loss_vs_validation(scores, runs):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    for method, trials in scores.items():
        label, color, marker = METHODS[method]
        losses = [runs[method, rate]["final_loss"] for rate, _ in trials]
        ax.scatter(losses, [accuracy for _, accuracy in trials], color=color, marker=marker,
                   label=label, s=60, zorder=3)
        for loss, (rate, accuracy) in zip(losses, trials):
            ax.annotate(format_rate(rate), (loss, accuracy), xytext=(6, 5),
                        textcoords="offset points", color="#333333", fontsize=11)

    ax.set(xlabel="Final training loss", ylabel="Validation accuracy",
           title="GSM8K validation accuracy vs. final training loss")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.margins(x=0.09, y=0.14)
    ax.invert_xaxis()
    ax.legend(frameon=False, loc="lower left", title="Fine-tuning method")
    ax.grid(alpha=0.24)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "validation_accuracy_vs_training_loss.png", dpi=220)
    plt.close(fig)


def plot_training_cost(scores, runs):
    leaders = [(method, max(trials, key=lambda trial: trial[1])[0])
               for method, trials in scores.items()]
    methods = [method for method, _ in leaders]
    fig, axes = plt.subplots(ncols=2, figsize=(8.2, 3.1), sharey=True, layout="constrained")
    fig.suptitle("Training cost of the validation leaders", fontsize=14)
    for ax, (field, label) in zip(axes, (("peak_gpu_memory_gb", "Peak GPU memory (GiB)"),
                                       ("train_minutes", "Training time (minutes)"))):
        values = [runs[key][field] for key in leaders]
        bars = ax.barh(range(len(values)), values, color=[METHODS[method][1] for method in methods],
                       height=0.52)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=12)
        ax.set(xlabel=label, xlim=(0, max(values) * 1.23))
        ax.grid(axis="x", alpha=0.24)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(range(len(methods)), [METHODS[method][0] for method in methods])
    axes[0].invert_yaxis()
    fig.savefig(FIGURES / "finetuning_training_cost.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    validation_scores = load_validation_scores()
    training_runs = load_training_runs()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_validation(validation_scores)
    plot_loss_vs_validation(validation_scores, training_runs)
    plot_training_cost(validation_scores, training_runs)