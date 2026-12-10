# Makes the four poster charts from our saved results (no typed-in numbers).
#   Training info:   results/training/<run>.json         (lr, final_loss, method)
#   Val accuracy:    results/gsm8k/<any subfolder>/gsm8k_<run>_val_summary.json
#   Base model:      results/gsm8k/<any subfolder>/gsm8k_base_val_summary.json
#   4-bit chart:     gsm8k_base(_4bit)_test_summary.json + results/lm_eval_base(_4bit)/ JSONs
# Run from the repo folder:  python scripts/make_poster_charts.py
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")  # save images without opening a window
import matplotlib.pyplot as plt

# Work from the repo folder (one level above scripts/), no matter where we run this from
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)

COLORS = {"lora": "#257de0", "full": "#f47230", "qlora": "#1a9e77"}
NAMES = {"lora": "LoRA", "full": "Full fine-tuning", "qlora": "QLoRA"}
MARKERS = {"lora": "o", "full": "s", "qlora": "^"}
INK, MUTED = "#222222", "#555555"
# Charts are drawn at the size they will be PRINTED, so text stays readable.
# Measure the box on the poster and set this (in inches). Then place each image
# on the poster at exactly this width -- don't shrink it.
CHART_WIDTH = 8.3
plt.rcParams.update({"font.size": 20, "axes.labelsize": 20, "xtick.labelsize": 18,
                     "ytick.labelsize": 18})


def load(path):
    with open(path) as f:
        return json.load(f)


def find_eval(run):
    # Look for the val summary in results/gsm8k or any subfolder (base/, lora/, ...).
    # Some full fine-tuning evals were saved without "_r16", so try that name too.
    for name in [run, run.replace("_r16", "")]:
        hits = glob.glob(f"results/gsm8k/**/gsm8k_{name}_val_summary.json", recursive=True)
        if hits:
            return hits[0]
    return None


def get_field(train, path, names):
    # Older runs saved some values under different names, so try each one
    for name in names:
        if name in train:
            return train[name]
    return None


def get_lr(train, path):
    lr = get_field(train, path, ["lr", "learning_rate"])
    if lr is None:  # fall back to the file name, e.g. lora_r16_lr0.0002.json
        match = re.search(r"lr([0-9.]+(?:e-?[0-9]+)?)", os.path.splitext(os.path.basename(path))[0])
        lr = float(match.group(1)) if match else None
    return float(lr) if lr is not None else None


def lr_label(lr):
    # 0.0002 -> "2e-4",  2.5e-05 -> "2.5e-5",  1.25e-06 -> "1.25e-6"
    mantissa, exponent = f"{lr:.2e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e7e7e7")
    ax.set_axisbelow(True)


# ---------- Collect one row per finished training run ----------
base_acc = load(find_eval("base"))["accuracy"] * 100
# QLoRA starts from the 4-bit model, so it gets its own comparison line
base4_path = find_eval("base_4bit")
base4_acc = load(base4_path)["accuracy"] * 100 if base4_path else None

runs = []
for path in sorted(glob.glob("results/training/*.json")):
    train = load(path)
    if "pilot" in path or "pilot" in train.get("run", ""):
        continue  # pilots were only for timing/memory
    run = train.get("run", os.path.basename(path)[:-5])  # file name without .json
    method = train.get("method", run.split("_")[0])
    lr = get_lr(train, path)
    loss = get_field(train, path, ["final_loss", "train_loss"])
    if lr is None or loss is None:
        print(f"Skipping {path}: missing learning rate or final loss. Keys in file: {list(train)}")
        continue
    eval_path = find_eval(run)
    if eval_path is None:
        print("No validation results found for", run)
        continue
    runs.append({
        "method": method,
        "lr": lr,
        "loss": loss,
        "acc": load(eval_path)["accuracy"] * 100,
        "memory": get_field(train, path, ["peak_gpu_memory_gb", "peak_memory_gb"]),
        "minutes": get_field(train, path, ["train_minutes", "training_minutes"]),
    })

# print a table so we can check the numbers against our notes
print(f"\nBase model: {base_acc:.1f}%")
if base4_acc:
    print(f"4-bit base model: {base4_acc:.1f}%")
print(f"{'method':8} {'lr':>8} {'loss':>7} {'val acc':>8}")
for r in sorted(runs, key=lambda r: (r["method"], r["lr"])):
    print(f"{r['method']:8} {lr_label(r['lr']):>8} {r['loss']:7.3f} {r['acc']:7.1f}%")

methods = [m for m in ["lora", "qlora", "full"] if any(r["method"] == m for r in runs)]


# ---------- Chart 1: accuracy at each learning rate (bars) ----------
fig, ax = plt.subplots(figsize=(CHART_WIDTH, CHART_WIDTH * 0.8))
x = 0
for m in methods:
    group = sorted([r for r in runs if r["method"] == m], key=lambda r: r["lr"])
    xs = list(range(x, x + len(group)))
    accs = [r["acc"] for r in group]
    ax.bar(xs, accs, width=0.8, color=COLORS[m], zorder=2)
    top = max(group, key=lambda r: r["acc"])
    top_x = xs[group.index(top)]
    ax.text(top_x, top["acc"] + 1.2, f"{top['acc']:.1f}", ha="center", fontsize=22,
            fontweight="bold", color=INK, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for xi, r in zip(xs, group):  # learning rate under each bar, turned sideways
        ax.text(xi, -1.5, lr_label(r["lr"]), ha="center", va="top", rotation=90,
                fontsize=17, color=MUTED)
    ax.text((xs[0] + xs[-1]) / 2, -15, NAMES[m] if m != "full" else "Full FT", ha="center", va="top", fontsize=22,
            fontweight="bold", color=INK)
    x += len(group) + 1  # gap between methods

ax.axhline(base_acc, color=INK, linestyle="--", linewidth=2, zorder=1.5)
key = f"- - -  no training ({base_acc:.1f})"
if base4_acc and "qlora" in methods:
    ax.axhline(base4_acc, color=INK, linestyle=":", linewidth=2.2, zorder=1.5)
    key += f"      · · ·  4-bit, no training ({base4_acc:.1f})"
ax.text(0, 1.03, key, transform=ax.transAxes, fontsize=17, color=INK)
ax.set_xticks([])
ax.set_xlim(-1.0, x - 1.3)
ax.set_ylim(0, 60)
ax.set_ylabel("Validation accuracy (%)")
style(ax)
ax.spines["bottom"].set_visible(False)
fig.subplots_adjust(left=0.12, right=0.99, top=0.92, bottom=0.27)
plt.savefig(f"{OUT}/accuracy_by_lr.png", dpi=300)
plt.close(fig)


# ---------- Chart 2: final training loss vs. accuracy, one panel per method ----------
fig, axes = plt.subplots(1, len(methods), figsize=(CHART_WIDTH, CHART_WIDTH * 0.75),
                         sharey=True, sharex=True)
if len(methods) == 1:
    axes = [axes]
all_loss = [r["loss"] for r in runs]
for ax, m in zip(axes, methods):
    group = sorted([r for r in runs if r["method"] == m], key=lambda r: r["lr"])
    top = max(group, key=lambda r: r["acc"])
    lowest = min(group, key=lambda r: r["loss"])

    # the right "no training" line for this method
    if m == "qlora" and base4_acc:
        ax.axhline(base4_acc, color=INK, linestyle=":", linewidth=2.2, zorder=1)
    else:
        ax.axhline(base_acc, color=INK, linestyle="--", linewidth=2, zorder=1)

    ax.plot([r["loss"] for r in group], [r["acc"] for r in group],
            color=COLORS[m], linewidth=2.5, alpha=0.5, zorder=2)  # in learning-rate order
    ax.scatter([r["loss"] for r in group], [r["acc"] for r in group], color=COLORS[m],
               marker=MARKERS[m], s=150, zorder=3, edgecolors="white", linewidths=1.5)

    # label only the two runs that tell the story
    ax.scatter([top["loss"]], [top["acc"]], s=480, facecolors="none", edgecolors=INK,
               linewidths=2.2, zorder=4)
    ax.annotate(f"{top['acc']:.1f}%", (top["loss"], top["acc"]), textcoords="offset points",
                xytext=(0, 16), ha="center", fontsize=19, fontweight="bold", color=INK)
    if lowest is not top:
        ax.annotate(f"{lowest['acc']:.1f}%", (lowest["loss"], lowest["acc"]),
                    textcoords="offset points", xytext=(-14, -4), ha="right", va="center",
                    fontsize=19, color=INK, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))

    ax.set_title(NAMES[m] if m != "full" else "Full FT", fontsize=22, fontweight="bold")
    ax.set_xlim(max(all_loss) + 0.03, min(all_loss) - 0.04)  # reversed: lower loss on the right
    ax.set_xticks([0.5, 0.4, 0.3])
    style(ax)

axes[0].set_ylabel("Validation accuracy (%)")
axes[0].set_ylim(min(r["acc"] for r in runs) - 6, max(r["acc"] for r in runs) + 6)
fig.supxlabel("Final training loss   (lower →)", fontsize=20)
fig.text(0.01, 0.955, "Bold, circled = best run.   Plain = lowest-loss run.",
         fontsize=17, color=INK)
fig.subplots_adjust(left=0.13, right=0.98, top=0.83, bottom=0.15, wspace=0.1)
plt.savefig(f"{OUT}/loss_vs_accuracy.png", dpi=300)
plt.close(fig)


# ---------- Chart 4: base model before training, normal vs. 4-bit (test sets) ----------
def newest(pattern):
    # newest matching file, or None (lm-eval may leave several results files)
    hits = glob.glob(pattern, recursive=True)
    return max(hits, key=os.path.getmtime) if hits else None


def lm_eval_scores(folder_names):
    # try each possible folder name (results were reorganized into results/lm_eval/<run>/)
    path = None
    for folder_name in folder_names:
        path = newest(f"results/**/{folder_name}/**/*.json")
        if path:
            break
    if path is None:
        return None
    print("   using", path)
    data = load(path)
    res = data.get("results", data)  # some files keep scores under "results"
    return {"ARC-Easy": res["arc_easy"]["acc_norm,none"] * 100,
            "HellaSwag": res["hellaswag"]["acc_norm,none"] * 100,
            "WinoGrande": res["winogrande"]["acc,none"] * 100}


gsm_normal = newest("results/gsm8k/**/gsm8k_base_test_summary.json")
gsm_4bit = newest("results/gsm8k/**/gsm8k_base_4bit_test_summary.json")
lm_normal = lm_eval_scores(["lm_eval/base", "lm_eval_base"])
lm_4bit = lm_eval_scores(["lm_eval/base_4bit", "lm_eval_base_4bit"])

missing = [name for name, found in [("gsm8k_base_test_summary.json", gsm_normal),
                                    ("gsm8k_base_4bit_test_summary.json", gsm_4bit),
                                    ("a JSON in results/lm_eval/base/", lm_normal),
                                    ("a JSON in results/lm_eval/base_4bit/", lm_4bit)]
           if not found]
if missing:
    print("\nSkipping the 4-bit chart. Could not find:")
    for name in missing:
        print("   -", name)
    print("   lm-eval JSONs found anywhere in results/:")
    for p in glob.glob("results/**/*.json", recursive=True):
        if "lm_eval" in p or "results_" in os.path.basename(p):
            print("     ", p)
else:
    normal = {"GSM8K": load(gsm_normal)["accuracy"] * 100, **lm_normal}
    quant = {"GSM8K": load(gsm_4bit)["accuracy"] * 100, **lm_4bit}
    chance = {"GSM8K": None, "ARC-Easy": 25, "HellaSwag": 25, "WinoGrande": 50}
    bench = list(normal)
    print("\nBase model on test sets (normal vs. 4-bit):")
    for b in bench:
        print(f"  {b:11} {normal[b]:5.1f}  {quant[b]:5.1f}")

    # normal = LoRA's blue (LoRA trains on the normal model), 4-bit = QLoRA's green
    # (QLoRA trains on the 4-bit model). To use other colors, change these two lines.
    DARK = COLORS["lora"]
    LIGHT = COLORS["qlora"]
    fig, ax = plt.subplots(figsize=(CHART_WIDTH, CHART_WIDTH * 0.68))
    w = 0.38
    for i, b in enumerate(bench):
        for j, (vals, color) in enumerate([(normal, DARK), (quant, LIGHT)]):
            xi = i + (j - 0.5) * (w + 0.03)
            ax.bar(xi, vals[b], width=w, color=color, zorder=2)
            ax.text(xi, vals[b] + 1, f"{vals[b]:.1f}", ha="center", fontsize=17, color=INK)
        if chance[b]:
            ax.plot([i - 0.45, i + 0.45], [chance[b]] * 2, ":", color=INK, linewidth=2.2, zorder=3)
    ax.set_xticks(range(len(bench)))
    ax.set_xticklabels(bench, fontsize=19)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Test accuracy (%)")
    # key along the top, like the other charts
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=DARK, label="Normal (16-bit)"), Patch(color=LIGHT, label="4-bit"),
               Line2D([], [], linestyle=":", color=INK, linewidth=2.2, label="Random guessing")]
    ax.legend(handles=handles, frameon=False, ncol=3, fontsize=17, loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1.4, columnspacing=1.2)
    style(ax)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.1)
    plt.savefig(f"{OUT}/base_4bit_comparison.png", dpi=300)
    plt.close(fig)


# ---------- Chart 3: memory and time for each method's best val run ----------
best = {m: max([r for r in runs if r["method"] == m], key=lambda r: r["acc"]) for m in methods}
print("\nBest val run per method (used for the cost chart):")
for m in methods:
    b = best[m]
    print(f"  {NAMES[m]:17} lr {lr_label(b['lr']):>7}  {b['acc']:.1f}%  "
          f"memory {b['memory']} GB  time {b['minutes']} min")

missing_cost = [m for m in methods if best[m]["memory"] is None or best[m]["minutes"] is None]
if missing_cost:
    print("Skipping the cost chart: no memory/time saved for", [NAMES[m] for m in missing_cost])
    raise SystemExit

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(CHART_WIDTH, CHART_WIDTH * 0.72))
ys = list(range(len(methods)))[::-1]  # first method on top
for ax, key, label, fmt, limit in [(ax1, "memory", "Peak GPU memory (GB)", "{:.1f} GB", 15),
                                   (ax2, "minutes", "Training time (minutes)", "{:.1f} min", None)]:
    vals = [best[m][key] for m in methods]
    ax.barh(ys, vals, height=0.7, color=[COLORS[m] for m in methods], zorder=2)
    for y, v in zip(ys, vals):  # value written inside the end of each bar
        ax.text(v - max(vals) * 0.02, y, fmt.format(v), ha="right", va="center",
                fontsize=19, color="white", fontweight="bold", zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([NAMES[m] if m != "full" else "Full FT" for m in methods], fontsize=19)
    ax.set_xlabel(label)
    ax.set_xlim(0, limit or max(vals) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color="#e7e7e7")
    ax.set_axisbelow(True)
ax1.axvline(12, color=INK, linestyle="--", linewidth=2)
ax1.text(12.2, ys[0], "GPU limit\n(12 GB)", ha="left", va="center", fontsize=17, color=INK)
fig.subplots_adjust(left=0.2, right=0.98, top=0.97, bottom=0.15, hspace=0.7)
plt.savefig(f"{OUT}/training_cost.png", dpi=300)
plt.close(fig)

print(f"\nSaved charts to {OUT}/ (each {CHART_WIDTH} inches wide -- place at 100%)")