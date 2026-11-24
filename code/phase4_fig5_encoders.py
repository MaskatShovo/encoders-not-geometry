# Figure 5: pooled duration-matched hierarchy lift for 8 frozen encoders (Step 40).
# Values copied from results/finegym_step40_encoder_benchmark_20261122T012006Z/step40_lift.csv. Nothing is re-scored.
import sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
BLUE, ORANGE, AQUA, PURPLE, GRAY, INK, SURF = '#2a78d6', '#eb6834', '#1baf7a', '#8e5bd0', '#8a8984', '#2b2b2b', '#fcfcfb'
rows = [  # label, family colour, lift, lo, hi
    ('VideoMAE-B, Kinetics-supervised', ORANGE, 0.348, 0.330, 0.366),
    ('DINOv2-L (image, per frame)', AQUA, 0.277, 0.257, 0.300),
    ('V-JEPA 2 ViT-g', BLUE, 0.257, 0.215, 0.297),
    ('V-JEPA 2 ViT-H', BLUE, 0.215, 0.172, 0.258),
    ('V-JEPA 2 ViT-L', BLUE, 0.203, 0.153, 0.251),
    ('VideoMAE-L', PURPLE, 0.162, 0.106, 0.210),
    ('VideoMAE-B', PURPLE, 0.153, 0.100, 0.201),
    ('CLIP ViT-L/14 (image, per frame)', GRAY, 0.138, 0.090, 0.191),
    ('Duration-only control', '#c9c8c4', 0.032, 0.022, 0.043)]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})
fig, ax = plt.subplots(figsize=(6.4, 3.4), facecolor=SURF); ax.set_facecolor(SURF)
n = len(rows)
for i, (lab, c, m, lo, hi) in enumerate(rows):
    y = n - 1 - i; ax.barh(y, m, color=c, height=0.62); ax.plot([lo, hi], [y, y], color=INK, lw=1.1)
    ax.text(hi + 0.006, y, f'{m:.3f}', va='center', fontsize=8, color=INK)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlabel('Duration-matched hierarchy lift (pooled Tests A+B+C, 95% CI)')
ax.set_xlim(0, 0.52)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label='video, feature prediction'), Patch(color=PURPLE, label='video, pixel reconstruction'),
                   Patch(color=ORANGE, label='video, + action labels'), Patch(color=AQUA, label='image, self-distillation'),
                   Patch(color=GRAY, label='image, language-supervised')], loc='lower right', fontsize=7, frameon=False)
fig.tight_layout()
for ext in ['png', 'pdf']: fig.savefig(f'{OUT}/fig5_encoder_benchmark.{ext}', dpi=300, facecolor=SURF)
print('saved')
