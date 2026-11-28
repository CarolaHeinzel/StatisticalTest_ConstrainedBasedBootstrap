"""
One figure replacing both fst_overview and power_vs_M: rejection rate against
the number of markers, one colour per F_ST, solid = power at
T = eps + 0.10, dashed = level at T = eps. Rows: K. Columns: eps.
"""
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 14, "legend.fontsize": 11,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})

FSTS = [0.025, 0.05, 0.1]
COLORS = {0.025: "#9ec5e3", 0.05: "#3f82bd", 0.1: "#08244a"}
MARKERS = {0.025: "o", 0.05: "s", 0.1: "^"}
EPSS = [0.75, 0.85, 0.95]
MS = [100, 200, 500, 1000, 2000, 5000]

D = {}
SRC = sys.argv[1] if len(sys.argv) > 1 else "../results/fst.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "../results/fig_fst_comparison.png"

for l in open(SRC):
    r = json.loads(l)
    D[(r["fst"], r["K"], r["M"], r["eps"], r["T"])] = r["reject"]


def series(fst, K, eps, T):
    ms = sorted({k[2] for k in D if k[0] == fst and k[1] == K and k[3] == eps
                 and abs(k[4] - T) < 1e-9})
    return ms, [D[(fst, K, m, eps, T)] for m in ms]


fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0), sharey=True)
for i, K in enumerate((2, 5)):
    for j, eps in enumerate(EPSS):
        ax = axes[i, j]
        T1 = round(min(eps + 0.10, 0.99), 2)
        for fst in FSTS:
            ms, ys = series(fst, K, eps, T1)
            if ms:
                ax.plot(ms, ys, marker=MARKERS[fst], color=COLORS[fst], lw=2, ms=6.5,
                        markeredgecolor="white", markeredgewidth=0.7,
                        label=rf"$F_{{ST}}={fst}$")
            ms0, ys0 = series(fst, K, eps, eps)
            if ms0:
                ax.plot(ms0, ys0, ls="--", lw=1.1, color=COLORS[fst], alpha=0.7, zorder=1)
        ax.axhline(0.05, color="#999999", ls=":", lw=1.1, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(MS)
        ax.set_xticklabels([str(m) for m in MS], fontsize=10)
        ax.set_xticks([], minor=True)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, color="#dddddd", lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(rf"$K={K}$, $\varepsilon_\infty={eps}$", fontsize=13)
        if i == 1:
            ax.set_xlabel("$M$ (log scale)")
        if j == 0:
            ax.set_ylabel("Proportion of rejection")
axes[0, 0].legend(loc="upper left", framealpha=0.95)
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT)
