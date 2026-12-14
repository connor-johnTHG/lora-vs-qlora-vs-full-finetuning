"""
make_forgetting_figure.py - learning vs. forgetting for each method's final model.

Each bar is how much a method's score CHANGED from the model it started from:
  LoRA and full fine-tuning -> compared with the normal (16-bit) base model
  QLoRA                     -> compared with the 4-bit base model
GSM8K (test set) = math learned. ARC-Easy, HellaSwag, WinoGrande = general skills
(a bar below 0 means forgetting). Error bars are about +/-1 standard error.

Run from the repo's top folder:   python scripts/make_forgetting_figure.py
Saves: results/figures/learning_vs_forgetting.png
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")  # save the image without opening a window
import matplotlib.pyplot as plt

# Work from the repo folder (one level above scripts/), no matter where this is run from
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Each method's final model = its best learning rate on VALIDATION, chosen before testing
FINAL_RUNS = {"lora": "lora_r16_lr2.5e-05",
              "qlora": "qlora_r16_lr0.0001",
              "full": "full_r16_lr2.5e-06"}
NAMES = {"lora": "LoRA", "qlora": "QLoRA", "full": "Full FT"}
COLORS = {"lora": "#257de0", "qlora": "#1a9e77", "full": "#f47230"}   # same as the poster
INK, MUTED = "#222222", "#555555"
BENCH = ["GSM8K", "ARC-Easy", "HellaSwag", "WinoGrande"]

CHART_WIDTH = 8.3   # inches; place it on the poster at this width (don't shrink it)
plt.rcParams.update({"font.size": 20, "axes.labelsize": 19, "xtick.labelsize": 17,
                     "ytick.labelsize": 17})


def newest(pattern):
    # newest file matching the pattern, or None
    hits = glob.glob(pattern, recursive=True)
    return max(hits, key=os.path.getmtime) if hits else None


def load(path):
    with open(path) as f:
        return json.load(f)


def gsm8k_test(run):
    # (accuracy %, standard error %) on the GSM8K test set
    path = newest(f"results/gsm8k/**/gsm8k_{run}_test_summary.json")
    if path is None:
        return None
    d = load(path)
    p, n = d["accuracy"], d.get("total", 1319)
    return p * 100, (p * (1 - p) / n) ** 0.5 * 100


def lm_eval(folder):
    # {benchmark: (accuracy %, standard error %)} from lm-eval's results file(s).
    # A folder can hold several JSON files (e.g. one per benchmark), so read them all,
    # oldest first, letting newer files win if the same benchmark appears twice.
    paths = sorted(glob.glob(f"results/**/{folder}/**/*.json", recursive=True), key=os.path.getmtime)
    if not paths:
        return None
    res = {}
    for path in paths:
        data = load(path)
        if not isinstance(data, dict):
            continue
        if "results" in data:                       # {"results": {"arc_easy": {...}, ...}}
            res.update(data["results"])
        elif any(k.startswith("acc") for k in data):  # just the scores: use the file name (arc_easy.json)
            res[os.path.splitext(os.path.basename(path))[0]] = data
        else:                                        # {"arc_easy": {...}, ...}
            res.update({k: v for k, v in data.items() if isinstance(v, dict)})
    keys = {"ARC-Easy": ("arc_easy", "acc_norm"),      # same metrics as our baselines
            "HellaSwag": ("hellaswag", "acc_norm"),
            "WinoGrande": ("winogrande", "acc")}
    missing = [task for task, _ in keys.values() if task not in res]
    if missing:
        print(f"  {folder}: no results for {missing} in these files:")
        for path in paths:
            print("     ", path)
        return None
    return {name: (res[task][f"{metric},none"] * 100, res[task][f"{metric}_stderr,none"] * 100)
            for name, (task, metric) in keys.items()}


def all_scores(run, folder):
    g, lm = gsm8k_test(run), lm_eval(folder)
    if not (g and lm):
        return None
    return {"GSM8K": g, **lm}


# ----- 1. Starting models -----
starts = {"normal": all_scores("base", "lm_eval/base"),
          "4bit": all_scores("base_4bit", "lm_eval/base_4bit")}

# ----- 2. Change for each method's final model -----
changes = {}
print("Change from starting model (points), +/- about 1 standard error:")
for m, run in FINAL_RUNS.items():
    start = starts["4bit" if m == "qlora" else "normal"]
    after = all_scores(run, f"lm_eval/{run}")
    if not (start and after):
        print(f"  {NAMES[m]:8} not ready (needs GSM8K test + lm-eval results for {run})")
        continue
    # change = after - before; error combines both scores' standard errors
    changes[m] = {b: (after[b][0] - start[b][0], (after[b][1] ** 2 + start[b][1] ** 2) ** 0.5)
                  for b in BENCH}
    print(f"  {NAMES[m]:8} " + "   ".join(f"{b} {changes[m][b][0]:+.1f} (±{changes[m][b][1]:.1f})"
                                         for b in BENCH))

if not changes:
    raise SystemExit("No final model has all its results yet.")

# ----- 3. Draw -----
# Instead of 12 error bars, each benchmark gets one gray band = +/-2 standard errors
# (the largest of the three methods). A bar inside the band is no real change.
fig, ax = plt.subplots(figsize=(CHART_WIDTH, CHART_WIDTH * 0.76))
methods = list(changes)
w = 0.8 / len(methods)
for i, b in enumerate(BENCH):
    band = 2 * max(changes[m][b][1] for m in methods)
    ax.fill_between([i - 0.46, i + 0.46], -band, band, color="#e9e9e9", zorder=1, linewidth=0)

for j, m in enumerate(methods):
    xs = [i + (j - (len(methods) - 1) / 2) * w for i in range(len(BENCH))]
    vals = [changes[m][b][0] for b in BENCH]
    ax.bar(xs, vals, width=w * 0.9, color=COLORS[m], label=NAMES[m], zorder=2)
    for x, b, v in zip(xs, BENCH, vals):
        real = abs(v) > 2 * max(changes[mm][b][1] for mm in methods)   # outside the gray band
        ax.text(x, v + (0.35 if v >= 0 else -0.35), f"{v:+.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=15 if real else 12,
                fontweight="bold" if real else "normal", color=INK if real else "#8a8a8a", zorder=4)

ax.axhline(0, color=INK, linewidth=1.6, zorder=3)
ax.axvline(0.5, color="#bbbbbb", linewidth=1.2, linestyle="--", zorder=1)
ax.set_xticks(range(len(BENCH)))
ax.set_xticklabels(["GSM8K (math)", "ARC-Easy", "HellaSwag", "WinoGrande"])
# starting scores under each benchmark name (normal base, and 4-bit base for QLoRA)
for i, b in enumerate(BENCH):
    line = f"start {starts['normal'][b][0]:.1f}%"
    if starts["4bit"] and "qlora" in methods:
        line += f"\n(4-bit {starts['4bit'][b][0]:.1f}%)"
    ax.text(i, -0.1, line, transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=13, color=MUTED)
ax.text(1.5, -0.3, "Start = % of questions the model answered correctly before fine-tuning",
        transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=13,
        color=MUTED, style="italic")

ax.text(0, 1.01, "Learned", transform=ax.get_xaxis_transform(), ha="center", fontsize=16,
        fontweight="bold", color=INK)
ax.text(2, 1.01, "Forgot?  (below start = forgetting)", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=16, fontweight="bold", color=INK)
highest = max(v for m in changes for v, e in changes[m].values())
lowest = min(min(v, -2 * e) for m in changes for v, e in changes[m].values())
ax.set_ylim(min(lowest, 0) - 1.5, highest + 2)
ax.yaxis.set_major_locator(plt.MultipleLocator(5))
# the 0 line is the starting model, so label it that way on the axis
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "start" if v == 0 else f"{v:+.0f}"))
ax.set_ylabel("Change vs. starting model (points)")
from matplotlib.patches import Patch
handles = ax.get_legend_handles_labels()[0] + [Patch(color="#e9e9e9", label="within noise")]
ax.legend(handles=handles, frameon=False, ncol=4, fontsize=15, loc="lower left",
          bbox_to_anchor=(-0.02, 1.08), handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
fig.subplots_adjust(left=0.15, right=0.99, top=0.82, bottom=0.25)

os.makedirs("results/figures", exist_ok=True)
plt.savefig("results/figures/learning_vs_forgetting.png", dpi=300)
print("Saved results/figures/learning_vs_forgetting.png")