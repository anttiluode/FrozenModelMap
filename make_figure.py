"""Figure 1 of FrozenModelMap: a few units carry the effect, matched random units do not.

Every value is copied from a finished, preregistered report (sources in PAPER.md, table 1).
No value here is computed or simulated. Run: py -3.13 make_figure.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
CHOSEN = "#257de0"   # categorical slot 1
RANDOM = "#f47230"   # categorical slot 2 (below 3:1 on white: values are printed as text)

# (group, label, chosen, random)
ROWS = [
    ("Transformers, rotary clock at half speed", None, None, None, None),
    ("", "Qwen3-1.7B induction, 6 of 448 heads: damage repaired", 0.985, 0.000, "0.985 / 0.000"),
    ("", "SmolLM2-1.7B induction, 6 of 768 heads: damage repaired", 0.947, 0.002, "0.947 / 0.002"),
    ("", "Pythia-1b induction, 6 of 128 heads: damage repaired", 0.963, 0.028, "0.963 / 0.028"),
    ("", "Qwen3-1.7B text loss, 6 heads: damage repaired", 0.807, 0.051, "0.807 / 0.051"),
    ("", "SmolLM2-1.7B text loss, 6 heads: damage repaired", 0.384, 0.020, "0.384 / 0.020"),
    ("", "Qwen3-1.7B Jacobian lens, 27 of 224 kv groups: change reproduced", 0.94, 0.19, "0.94  / 0.19 "),
    ("Mamba-1.4B, recurrent state copied from prompt A into prompt B mid-filler", None, None, None, None),
    ("", "capital, 8 of 48 layers: answer gap moved", 0.99, 0.009, "0.99  / 0.009"),
    ("", "country, 128 of 4,096 channels: share of layer 36's transfer", 0.93, 0.001, "0.93  / 0.001"),
    ("", "new descriptions, 128 channels: share of layer 36's transfer", 0.958, 0.0006, "0.958 / 0.0006"),
]

fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)

n = len(ROWS)
ys = list(range(n))[::-1]
figy = blended_transform_factory(fig.transFigure, ax.transData)
for y, (group, label, c, r, txt) in zip(ys, ROWS):
    if label is None:
        ax.text(0.015, y, group, ha="left", va="center", fontsize=9.5, color=TEXT,
                fontweight="bold", transform=figy, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        continue
    ax.text(-0.02, y, label, ha="right", va="center", fontsize=8.8, color=TEXT,
            transform=ax.get_yaxis_transform())
    ax.plot([r, c], [y, y], color="#bdbdbd", lw=2, solid_capstyle="round", zorder=1)
    ax.scatter([r], [y], s=70, color=RANDOM, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.scatter([c], [y], s=70, color=CHOSEN, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.text(1.04, y, txt, ha="left", va="center", fontsize=8.8,
            color=TEXT, transform=ax.get_yaxis_transform(), family="monospace")

ax.text(1.04, n - 0.45, "chosen / random", ha="left", va="center", fontsize=8.5,
        color=TEXT2, transform=ax.get_yaxis_transform())

ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.7, n - 0.3)
ax.set_yticks([])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1 (all of it)"], color=TEXT2, fontsize=8.5)
ax.tick_params(axis="x", length=0)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("share carried by the set (what it is a share of: end of each row label)", color=TEXT2, fontsize=9)

h1 = ax.scatter([], [], s=70, color=CHOSEN, label="the few units the method picked")
h2 = ax.scatter([], [], s=70, color=RANDOM, label="the same number of random units (median of draws)")
leg = fig.legend(handles=[h1, h2], loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2,
                frameon=False, fontsize=8.8, handletextpad=0.3, columnspacing=1.6)
for t in leg.get_texts():
    t.set_color(TEXT)

fig.subplots_adjust(left=0.45, right=0.84, top=0.88, bottom=0.1)
fig.savefig("figures/1_few_units.png", facecolor=SURFACE)
print("saved figures/1_few_units.png")
