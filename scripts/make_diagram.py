"""Draw the architecture diagram used in the report (figures/architecture.png)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "figures" / "architecture.png"

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")


def box(x, y, w, h, title, sub="", fc="#EAF1F8", ec="#3D6FA3"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (1.4 if sub else 0), title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1F2D3D")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.0, sub, ha="center", va="center", fontsize=8,
                color="#3E4C59")


def arrow(x1, y1, x2, y2, text="", color="#52606D", style="-|>", rad=0.0, tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 lw=1.3, color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(tx if tx is not None else (x1 + x2) / 2, ty if ty is not None else (y1 + y2) / 2,
                text, fontsize=7.8, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


box(1, 25, 13, 9, "GSM8K", "word problem")
sy = [44, 29.5, 15]
names = [("Solver 1: Algebraist", "variables + equations"),
         ("Solver 2: Backward Planner", "goal -> needed quantities"),
         ("Solver 3: Estimator-Checker", "estimate, compute, check")]
for y, (t, s) in zip(sy, names):
    box(24, y, 22, 8.5, t, s)
    arrow(14.5, 29.5, 23.5, y + 4.25)

box(57, 29.5 - 1, 16, 10.5, "Critic", "flags first wrong step\nin each solution",
    fc="#FDF0E1", ec="#D9822B")
box(82, 25, 16, 12, "Aggregator", "majority vote;\nCritic breaks ties", fc="#E3F4E8", ec="#2F8F4E")
box(82, 4, 16, 8, "Final answer", "", fc="#F5F7FA", ec="#52606D")

for y in sy:
    arrow(46.5, y + 4.25, 56.5, 34, color="#D9822B")
ax.text(51.5, 51, "solutions", fontsize=8, color="#D9822B", ha="center")

# revision loop
arrow(65, 28, 46.8, 17.5, "critique + peers' solutions\nsent back to solvers to revise", color="#C0392B", rad=-0.35,
      tx=60, ty=14)
ax.text(52, 3.5, "Debate loop: up to 2 rounds. Only flagged or minority solvers revise.\n"
                 "Early exit when all three solvers agree.", fontsize=8, color="#C0392B",
        ha="center")

arrow(73.5, 34, 81.5, 31, "", color="#2F8F4E")
arrow(46.5, 48.25, 81.5, 36.5, "unanimous: skip critic", color="#2F8F4E", rad=-0.15, tx=68, ty=49)
arrow(90, 24.5, 90, 12.5, color="#2F8F4E")

fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=220)
print("wrote", OUT)
