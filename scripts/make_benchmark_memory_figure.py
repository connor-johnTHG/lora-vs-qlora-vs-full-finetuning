"""Plot peak PyTorch CUDA allocations for the selected fine-tuned models."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path("results")
MODELS = [
    ("LoRA", "lora", "lora_r16_lr2.5e-05", "#257DE0"),
    ("QLoRA", "qlora", "qlora_r16_lr0.0001", "#1A9E77"),
    ("Full fine-tuning", "full", "full_r16_lr2.5e-06", "#F47230"),
]
TASKS = ["arc_easy", "hellaswag", "winogrande"]
LABELS = ["Training", "GSM8K", "ARC-Easy", "HellaSwag", "WinoGrande"]
PEAK = "peak_gpu_memory_allocated_gib"


def read_json(path):
    return json.loads(path.read_text())


def training_peak(run):
    path = RESULTS / "training" / f"{run}.json"
    if not path.is_file():
        path = Path("scripts") / path
    return read_json(path)["peak_gpu_memory_gb"]


def main():
    fig, (training_ax, eval_ax) = plt.subplots(
        ncols=2, gridspec_kw={"width_ratios": [1.2, 4]}, figsize=(11, 4.5), layout="constrained"
    )
    missing_models = []
    legend_handles = []
    for position, (label, method, run, color) in enumerate(MODELS):
        gsm_path = RESULTS / "gsm8k" / method / f"gsm8k_{run}_test_summary.json"
        lm_dir = RESULTS / "lm_eval" / run
        paths = [gsm_path, *(lm_dir / f"{task}.json" for task in TASKS)]
        peaks = [read_json(path).get(PEAK) if path.is_file() else None for path in paths]
        if None in peaks:
            missing_models.append(label)
        offset = (position - (len(MODELS) - 1) / 2) * 0.25
        recorded = [(i + offset, peak) for i, peak in enumerate(peaks) if peak is not None]
        training_bars = training_ax.bar([offset], [training_peak(run)], width=0.22, color=color, label=label)
        legend_handles.append(training_bars)
        eval_bars = eval_ax.bar([x for x, _ in recorded], [peak for _, peak in recorded],
                               width=0.22, color=color)
        for axis, bars in ((training_ax, training_bars), (eval_ax, eval_bars)):
            axis.bar_label(bars, fmt="%.2f", padding=3)

    training_ax.set_xticks([0], LABELS[:1])
    eval_ax.set_xticks(range(len(TASKS) + 1), LABELS[1:])
    for axis in (training_ax, eval_ax):
        axis.set_ylabel("Peak allocated GPU memory (GiB)")
        axis.set_ylim(0, axis.get_ylim()[1] * 1.26)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    eval_ax.legend(handles=legend_handles, loc="upper left", ncol=3, frameon=False)
    if missing_models:
        eval_ax.set_xlabel(f"Evaluation measurements unavailable for {', '.join(missing_models)}")
    fig.suptitle("Peak GPU memory during training and evaluation")
    output = RESULTS / "figures" / "peak_gpu_memory_by_benchmark.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
