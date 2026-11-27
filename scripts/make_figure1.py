"""Fig. 1: per-subject frame F1 under leave-one-subject-out (LOSO), one marker per detector.

Usage:
    python scripts/make_figure1.py [results_dir] [out.pdf]

Reads results/loso_per_subject_f1.csv and results/clinical_per_subject.csv (for clip counts)
and writes a vector PDF sized for one IEEE column (3.5 in wide).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES.parent / "figures" / "fig1_loso_per_subject.pdf"

NAMES = {"crnn": "CRNN", "cdnn": "CDNN", "celik": "CWT-CNN", "hubert": "HuBERT + head"}
STYLE = {  # colour-blind-safe (Okabe-Ito) colours plus distinct markers, so the figure also reads in greyscale
    "crnn": dict(color="#0072B2", marker="o"),
    "cdnn": dict(color="#E69F00", marker="s"),
    "celik": dict(color="#009E73", marker="^"),
    "hubert": dict(color="#000000", marker="D"),
}

f1 = pd.read_csv(RES / "loso_per_subject_f1.csv")
f1 = f1[f1["model"].isin(NAMES)]
clin = pd.read_csv(RES / "clinical_per_subject.csv")
clips = (clin[(clin["model"] == "crnn") & (clin["subset"] == "all")]
         .set_index("subject")["n_clips"].astype(int))

wide = f1.pivot(index="subject", columns="model", values="f1")
assert wide.shape == (18, 4) and not wide.isna().any().any(), wide.shape
order = wide.mean(axis=1).sort_values().index            # lowest mean F1 at the bottom
median_all = float(f1["f1"].median())

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 3.15))
for i, s in enumerate(order):
    row = wide.loc[s]
    ax.plot([row.min(), row.max()], [i, i], color="0.8", lw=3, solid_capstyle="round", zorder=1)
    for m in NAMES:
        ax.scatter(row[m], i, s=11, zorder=3, linewidths=0, **STYLE[m])
ax.axvline(median_all, color="0.45", lw=0.6, ls="--", zorder=0)
ax.text(median_all + 0.01, len(order) - 0.35, f"median {median_all:.2f}", fontsize=6, color="0.3", va="bottom")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{s} ({clips[s]})" for s in order])
ax.set_ylim(-0.6, len(order) - 0.1)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Frame F1 on the held-out subject")
ax.set_ylabel("Subject (clips)")
ax.grid(axis="x", color="0.9", lw=0.4)
ax.tick_params(length=2, width=0.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
handles = [plt.Line2D([], [], ls="", markersize=3.5, label=NAMES[m], **STYLE[m]) for m in NAMES]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False,
          handletextpad=0.2, columnspacing=0.8, fontsize=6.5)
fig.tight_layout(pad=0.2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=300)
print("wrote", OUT, "| subjects", len(order), "| median of all 72 scores", round(median_all, 3))
