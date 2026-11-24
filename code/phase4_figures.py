# Phase 4 figures. Reads saved results (no metric is re-scored). Fig 3 re-applies the frozen TCH checkpoints
# (sha-verified) to stored embeddings only to plot radii - same computation as Step 35 H1, no labels.
import os, ast, json, glob, hashlib, datetime
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
T = sorted(glob.glob(f'{R}/finegym_phase4_tables_*'))[-1]
B = f'{R}/finegym_step35_testB_20261112T180039Z'; A = f'{R}/finegym_step31_test_20261110T175609Z'
RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_phase4_figures_{RUN}'; os.makedirs(OUT)
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
def save(fig, n): fig.savefig(f'{OUT}/{n}.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{OUT}/{n}.pdf', bbox_inches='tight'); plt.close(fig)

# ---------- Fig 1: cross-video lift, per-video dots + mean + 95% CI ----------
REPS = [('frozen_vjepa2_cosine', 'Frozen V-JEPA 2', BLUE), ('pca32_cosine', 'PCA-32', BLUE),
        ('step29A_euclidean_cosine', '29A Euclidean', AQUA), ('step29A_hyperbolic_geodesic', '29A hyperbolic', AQUA),
        ('tch_euclidean_distance', 'TCH Euclidean', ORANGE), ('tch_hyperbolic_geodesic', 'TCH hyperbolic', ORANGE),
        ('duration_only_control', 'Duration only (control)', GRAY)]
mA = pd.read_csv(glob.glob(f'{A}/*hierarchy_metrics*.csv')[0]); mB = pd.read_csv(f'{B}/testB_hierarchy_metrics.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (m, title) in zip(axes, [(mA, 'Test A (6 videos)'), (mB, 'Test B (10 videos)')]):
    m = m[m.pool == 'cross_video'].set_index('representation'); null = m.loc[[i for i in m.index if i.startswith('random_null')][0]]
    ax.axvline(0, color=INK2, lw=0.8); ax.axvspan(*ast.literal_eval(str(null.lift_ci95)), color=GRID, lw=0, label='random null 95% band')
    for y, (k, lab, c) in enumerate(REPS):
        if k not in m.index: ax.text(0.005, y, 'not evaluated', va='center', fontsize=7, color=INK2); continue
        r = m.loc[k]; pv = list(ast.literal_eval(str(r.per_video_lift)).values()); lo, hi = ast.literal_eval(str(r.lift_ci95))
        ax.scatter(pv, y + np.linspace(-0.18, 0.18, len(pv)), s=10, color=c, alpha=0.35, lw=0)
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round'); ax.scatter([r.lift], [y], s=40, color=c, edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.text(hi + 0.01, y, f'{r.lift:.3f}', va='center', fontsize=7.5, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left'); ax.set_xlabel('Cross-video hierarchy lift'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_yticks(range(len(REPS))); axes[0].set_yticklabels([l for _, l, _ in REPS]); axes[0].invert_yaxis()
axes[1].legend(loc='lower right', fontsize=7, frameon=False)
fig.text(0.0, -0.06, 'Large dot = mean over queries; bar = 95% video-bootstrap CI; small dots = per-video means. TCH was trained after Test A was scored.', fontsize=7, color=INK2)
save(fig, 'fig1_cross_video_lift')

# ---------- Fig 2: paired differences (forest plot) ----------
d = pd.read_csv(f'{T}/table3_paired_differences.csv')
NAME = {'frozen_vjepa2_cosine': 'frozen', 'pca32_cosine': 'PCA', 'duration_only_control': 'duration', 'step29A_hyperbolic_geodesic': '29A-hyp',
        'step29A_euclidean_cosine': '29A-euc', 'step29A_hyperbolic_cosine_ablation': '29A-hyp(cos)', 'tch_hyperbolic_geodesic': 'TCH-hyp',
        'tch_euclidean_distance': 'TCH-euc', 'tch_hyperbolic_cosine': 'TCH-hyp(cos)'}
fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(d) + 0.8))
for y, r in enumerate(d.itertuples()):
    lo, hi = ast.literal_eval(str(r.ci95)); sig = (lo > 0) or (hi < 0); c = BLUE if sig else GRAY
    ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round'); ax.scatter([r.mean_diff], [y], s=30, color=c, edgecolor=SURF, linewidth=1.2, zorder=3)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(len(d))); ax.set_yticklabels([f'Test {r.test_set}: {NAME.get(r.a, r.a)} − {NAME.get(r.b, r.b)}' for r in d.itertuples()]); ax.invert_yaxis()
ax.set_xlabel('Difference in cross-video lift (95% video-bootstrap CI)'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.scatter([], [], color=BLUE, s=30, label='CI excludes 0'); ax.scatter([], [], color=GRAY, s=30, label='CI includes 0'); ax.legend(fontsize=7, frameon=False, loc='lower right')
save(fig, 'fig2_paired_differences')

# ---------- Fig 3: TCH radius, clips vs parent windows (Test B) ----------
c34 = json.load(open(f'{R}/finegym_step34_tch/step34_completion.json'))['dev_validation_results']
with np.load(sorted(glob.glob(f'{R}/finegym_step28F_pca_*.npz'))[-1]) as z: MEAN, COMP = z['mean'].copy(), z['components'].copy()
def pca(X): return torch.tensor(normalize(((normalize(X, axis=1).astype(np.float32) - MEAN) @ COMP.T).astype(np.float32), axis=1).astype(np.float32))
class Head(nn.Module):
    def __init__(s):
        super().__init__(); s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.scale_c = nn.Parameter(torch.zeros(1)); s.scale_w = nn.Parameter(torch.zeros(1))
    def forward(s, x, w):
        t = x + 0.25 * s.delta(x); v = 0.70 * torch.exp(s.scale_w if w else s.scale_c) * t; n = v.norm(dim=-1, keepdim=True).clamp_min(1e-8); return torch.tanh(n) * v / n
plan = pd.read_csv(f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv').sort_values('element_id')
W = pd.read_csv(f'{R}/finegym_step33_context_windows/windows.csv'); W = W[W.subset == 'test_B']
Pc = pca(np.stack([torch.load(f'{ROOT}/features/finegym_test_B_vjepa2_step32d/{e}.pt', weights_only=True).float().numpy() for e in plan.element_id]))
Pw = pca(np.stack([torch.load(f'{ROOT}/features/finegym_context32_vjepa2_step33/{w}.pt', weights_only=True).float().numpy() for w in W.window_id]))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True); bins = np.linspace(0, 0.85, 35); radii = {}
for ax, g, title in zip(axes, ['hyperbolic', 'euclidean'], ['TCH hyperbolic (Poincaré ball)', 'TCH Euclidean (matched control)']):
    p = f'{ROOT}/models/finegym_step34_tch_{g}.pt'; assert hashlib.sha256(open(p, 'rb').read()).hexdigest() == c34[f'{g}_checkpoint_sha256']
    m = Head(); m.load_state_dict(torch.load(p, weights_only=True)['state_dict']); m.eval()
    with torch.no_grad(): rc, rw = m(Pc, False).norm(dim=-1).numpy(), m(Pw, True).norm(dim=-1).numpy()
    radii[g] = dict(clip_median=float(np.median(rc)), window_median=float(np.median(rw)))
    ax.hist(rw, bins=bins, color=ORANGE, alpha=0.85, label=f'32 s windows (n={len(rw)})', edgecolor=SURF, linewidth=0.6)
    ax.hist(rc, bins=bins, color=BLUE, alpha=0.75, label=f'clips (n={len(rc)})', edgecolor=SURF, linewidth=0.6)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left'); ax.set_xlabel('Distance from origin (radius)'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel('Count'); axes[0].legend(fontsize=7, frameon=False)
save(fig, 'fig3_tch_radius_testB')
json.dump(dict(stage='phase4-figures', utc=RUN, tables_source=T, radius_medians=radii, metrics_rescored=False), open(f'{OUT}/figures_completion.json', 'w'), indent=2)
print('FIGURES SAVED', OUT, json.dumps(radii))
