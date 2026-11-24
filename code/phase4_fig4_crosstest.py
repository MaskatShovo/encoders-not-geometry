# Figure 4: geometry and duration effects replicated across three sealed test sets (A, B, C).
# Every number is copied from the saved result files cited in the caption. Nothing is re-scored here.
import os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; OUT = f'{ROOT}/results/finegym_phase4_figures_20261113T140444Z'
BLUE, ORANGE, GRAY, INK, SURF = '#2a78d6', '#eb6834', '#8a8984', '#2b2b2b', '#fcfcfb'
geo = [  # (label, mean, lo, hi): hyperbolic - Euclidean, unmatched cross-video lift
    ('A  29A heads (self-sup.)', 0.004, -0.000, 0.008),
    ('B  29A heads (self-sup.)', 0.005, 0.001, 0.010),
    ('B  TCH (containment)', -0.018, -0.053, 0.014),
    ('C  29A heads (self-sup.)', -0.001, -0.0057, 0.0033),
    ('C  TCH (containment)', -0.009, -0.0306, 0.0114),
    ('C  oracle (label-supervised)*', -0.005, -0.0097, 0.0013)]
dur = [  # (label, mean, lo, hi): frozen V-JEPA 2 - duration-only
    ('A  all candidates', 0.089, 0.005, 0.167), ('A  duration-matched ±25%', 0.161, 0.092, 0.203),
    ('B  all candidates', 0.113, 0.001, 0.211), ('B  duration-matched ±25%', 0.163, 0.069, 0.242),
    ('C  all candidates', 0.144, 0.036, 0.245), ('C  duration-matched ±25%', 0.185, 0.081, 0.292)]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURF)
for ax, rows, col, title, band in [(axs[0], geo, BLUE, 'Hyperbolic − Euclidean (matched heads)', 0.03),
                                   (axs[1], dur, ORANGE, 'Frozen V-JEPA 2 − duration-only control', None)]:
    ax.set_facecolor(SURF); n = len(rows)
    if band: ax.axvspan(-band, band, color=GRAY, alpha=0.12, lw=0)
    ax.axvline(0, color=GRAY, lw=0.8)
    for i, (lab, m, lo, hi) in enumerate(rows):
        y = n - 1 - i; ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle='round'); ax.plot(m, y, 'o', color=col, ms=5)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.set_xlabel('Δ cross-video hierarchy lift (95% video-bootstrap CI)')
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ['png', 'pdf']: fig.savefig(f'{OUT}/fig4_crosstest_geometry_duration.{ext}', dpi=300, facecolor=SURF)
print('saved', OUT)
