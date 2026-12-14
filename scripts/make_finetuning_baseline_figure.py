"""Plot before-and-after accuracy using precision-matched baselines."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RESULTS = Path("results")
BENCHMARKS = [
    ("GSM8K", None, None),
    ("ARC-Easy", "arc_easy", "acc_norm,none"),
    ("HellaSwag", "hellaswag", "acc_norm,none"),
    ("WinoGrande", "winogrande", "acc,none"),
]
MODELS = [
    ("LoRA", "lora", "lora_r16_lr2.5e-05", "base"),
    ("QLoRA", "qlora", "qlora_r16_lr0.0001", "base_4bit"),
    ("Full fine-tuning", "full", "full_r16_lr2.5e-06", "base"),
]
PRECISION_LABELS = {"base": "BF16 base", "base_4bit": "4-bit base"}
BASE_COLORS = {"base": "#257DE0", "base_4bit": "#1A9E77"}
TUNED_COLOR = "#384454"
GUESSING_ACCURACY = {"ARC-Easy": 25, "HellaSwag": 25, "WinoGrande": 50}
GUESSING_LINE = {"color": "#394452", "linestyle": "--", "linewidth": 1.25}


def result_file(path):
    primary = RESULTS / path
    return primary if primary.is_file() else Path("scripts") / primary


def read_scores(method, run):
    gsm = result_file(f"gsm8k/{method}/gsm8k_{run}_test_summary.json")
    scores = [json.loads(gsm.read_text())["accuracy"]]
    lm_dir = Path("lm_eval") / run
    if run == "base":
        combined = next(
            candidate
            for root in (RESULTS, Path("scripts") / RESULTS)
            for candidate in sorted((root / lm_dir).rglob("results*.json"), reverse=True)
        )
    else:
        combined = result_file(lm_dir / "results.json")
    if combined.is_file():
        results = json.loads(combined.read_text())["results"]
        return scores + [results[task][metric] for _, task, metric in BENCHMARKS[1:]]

    for _, task, metric in BENCHMARKS[1:]:
        data = json.loads(result_file(lm_dir / f"{task}.json").read_text())
        scores.append(data["results"][task][metric])
    return scores


def main():
    baselines = {run: read_scores("base", run) for run in ("base", "base_4bit")}
    tuned = {run: read_scores(method, run) for _, method, run, _ in MODELS}
    positions = [0, 1, 2, 3.5, 4.5]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, layout="constrained")
    for index, (ax, (benchmark, _, _)) in enumerate(zip(axes.flat, BENCHMARKS)):
        entries = []
        for base, color in BASE_COLORS.items():
            entries.append((PRECISION_LABELS[base], baselines[base][index], color))
            entries.extend((label, tuned[run][index], TUNED_COLOR)
                           for label, _, run, matched_base in MODELS if matched_base == base)
        bars = ax.barh(positions, [score * 100 for _, score, _ in entries], height=0.67,
                       color=[color for _, _, color in entries])
        ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=10, color="#1F334A")
        if benchmark in GUESSING_ACCURACY:
            ax.axvline(GUESSING_ACCURACY[benchmark], **GUESSING_LINE, zorder=3, path_effects=[
                path_effects.Stroke(linewidth=2.5, foreground="white"), path_effects.Normal(),
            ])
        ax.set_title(benchmark, loc="left", fontsize=13, fontweight="bold")
        ax.set_yticks(positions, [label for label, _, _ in entries], fontsize=10)
        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold" if tick.get_text() in PRECISION_LABELS.values() else "normal")
        ax.invert_yaxis()
        ax.set_xticks(range(0, 81, 20))
        ax.set_xlim(0, 80)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A5B2C0")
        ax.tick_params(axis="both", length=0)
        ax.xaxis.grid(True, color="#E2E8F0")
        ax.set_axisbelow(True)

    fig.suptitle("Qwen2.5-0.5B accuracy before and after fine-tuning", fontsize=16, fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("Accuracy (%)")
    guessing_key = Line2D([], [], label="Random guessing", **GUESSING_LINE)
    fig.legend(handles=[guessing_key], loc="outside lower center", frameon=False)
    output = RESULTS / "figures" / "finetuning_vs_baseline_horizontal.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
