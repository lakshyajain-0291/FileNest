"""Figure 'cost' of the preprint: why exact covering-radius pruning costs about one scan.

Inputs (this folder):
  e7_recount.json  20 Newsgroups + Qwen3, 10k posts, radius sweep (sim/E7)
  e8_result.json   five dataset/encoder pairs at a 0.1% answer radius (sim/E8)
Output: paper/overleaf/figures/plot-cost.pdf
Colors follow paper/overleaf/figures/styles.tex (validated with the dataviz validator).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
E0 = HERE
OUT = HERE / "plot-cost.pdf"

BLUE, ORANGE, PURPLE, GRAY, INK = "#1F5EA6", "#D66800", "#7048A0", "#787878", "#222222"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.edgecolor": "#555555", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42,
})

e7 = json.loads((E0 / "e7_recount.json").read_text())
e8 = json.loads((E0 / "e8_result.json").read_text())

fig, (a, b) = plt.subplots(2, 1, figsize=(3.33, 3.15), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.62})

# (a) cost relative to a scan vs match radius
beta = [r["beta"] for r in e7]
series = [("D3_all_distances", "$D=3$, all distances", BLUE, "o"),
          ("D1_all_distances", "depth-1 test only", PURPLE, "s"),
          ("D3_docs_only", "$D=3$, documents only", ORANGE, "^")]
for key, label, color, m in series:
    y = [r[key] for r in e7]
    a.plot(beta, y, color=color, lw=1.2, marker=m, ms=3.2, mec="white", mew=0.5)
    a.annotate(label, (beta[-1], y[-1]), xytext=(3, 0), textcoords="offset points",
               va="center", fontsize=6, color=INK)
a.axhline(1.0, color=GRAY, lw=0.6, ls=(0, (3, 2)))
a.text(51, 0.93, "scan", fontsize=6, color=GRAY, va="top")
a.set_xlim(50, 96)
a.spines["bottom"].set_bounds(50, 82)
a.set_ylim(0, 1.6)
a.set_xticks([53, 60, 70, 80])
a.set_xlabel(r"match radius $\beta_q$ (degrees)")
a.set_ylabel("cost / brute-force scan")
a.set_title("(a) 20NG, Qwen3", fontsize=7, pad=3)

# (b) query-document angle mean +- sd, and the 0.1% radius
names = {"sift-128-euclidean": "SIFT", "glove-100-angular": "GloVe", "nytimes-256-angular": "NYTimes",
         "20ng-qwen3-asym": "20NG Qwen3", "20ng-bge-base-sym": "20NG bge"}
rows = list(reversed(e8))
for i, r in enumerate(rows):
    mu, sd = r["qdoc_mean_sd_deg"]
    b.plot([mu - sd, mu + sd], [i, i], color=BLUE, lw=1.2, solid_capstyle="round")
    b.plot(mu, i, "o", color=BLUE, ms=3.4, mec="white", mew=0.5)
    b.plot(r["beta_median_deg"], i, "D", color=ORANGE, ms=3.0, mec="white", mew=0.5)
b.set_yticks(range(len(rows)))
b.set_yticklabels([names[r["dataset"]] for r in rows])
b.set_xlim(25, 100)
b.set_ylim(-0.6, len(rows) - 0.4)
b.set_xlabel("angle (degrees)")
b.set_title("(b) five dataset and encoder pairs", fontsize=7, pad=3)
b.plot([], [], color=BLUE, lw=1.2, marker="o", ms=3.4, label=r"query–doc. angle, mean $\pm$ sd")
b.plot([], [], "D", color=ORANGE, ms=3.0, label="0.1% match radius (median)")
b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.42), ncol=2, frameon=False, fontsize=6,
         handlelength=1.4, borderaxespad=0, columnspacing=1.2)

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if ax is b else "y", color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)
