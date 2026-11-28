"""
Alternative to Table 1: empirical type I error at the boundary T = eps_inf,
against the number of markers, for the four scenarios of the general
evaluation.  The shaded band is the two-standard-error Monte Carlo interval
around the nominal level for 500 replicates.

Usage:  python make_fig_boundary.py [out.png]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 14, "legend.fontsize": 11,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})

OUT = sys.argv[1] if len(sys.argv) > 1 else "../results/fig_boundary.png"

MS = [50, 100, 200, 500, 1000]
ALPHA, NREP = 0.05, 500
SE = (ALPHA * (1 - ALPHA) / NREP) ** 0.5

SERIES = [
    (r"$K=2$, $\varepsilon_\infty=0.63$", [0.068, 0.048, 0.048, 0.058, 0.044],
     "#2a78d6", "o", "-"),
    (r"$K=2$, $\varepsilon_\infty=0.75$", [0.054, 0.048, 0.056, 0.054, 0.052],
     "#2a78d6", "s", "--"),
    (r"$K=5$, $\varepsilon_\infty=0.65$", [0.066, 0.086, 0.074, 0.044, 0.054],
     "#eb6834", "^", "-"),
    (r"$K=5$, $\varepsilon_\infty=0.75$", [0.042, 0.060, 0.052, 0.072, 0.072],
     "#eb6834", "D", "--"),
]

fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.axhspan(ALPHA - 2 * SE, ALPHA + 2 * SE, color="#cfcfcf", alpha=0.45, zorder=0,
           label=r"$\alpha \pm 2$ Monte Carlo s.e.")
ax.axhline(ALPHA, color="#777777", ls=":", lw=1.1, zorder=1)

x = np.arange(len(MS))
for (name, ys, color, marker, _ls), off in zip(SERIES, (-0.09, -0.03, 0.03, 0.09)):
    ax.plot(x + off, ys, ls="none", color=color, marker=marker, ms=8,
            markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in MS])
ax.set_xlim(-0.35, len(MS) - 0.65)
ax.set_ylim(0, 0.095)
ax.set_xlabel("$M$")
ax.set_ylabel("Type I error at $T=\\varepsilon_\\infty$")
ax.grid(True, axis="y", color="#dddddd", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
          frameon=False, columnspacing=1.6)
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT)
