# Step 34 - Temporal Containment Hyperbolic head (TCH) + matched Euclidean control. DEVELOPMENT DATA ONLY.
# Pre-registered (Plan v2 + A1). FIXED hyperparameters (no search). No action/set/apparatus labels in training.
# Input pipeline identical to Step 28F/29A: L2-normalise V-JEPA -> saved train-only PCA-32 -> L2-normalise.
# Training data: clips and their 32 s windows from the 3 development TRAIN videos. Validation videos: evaluation only.
import os, json, glob, hashlib, datetime, re
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import normalize
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
W33 = f'{R}/finegym_step33_context_windows'; EMW = f'{ROOT}/features/finegym_context32_vjepa2_step33'
OUT = f'{R}/finegym_step34_tch'; MOD = f'{ROOT}/models'; os.makedirs(OUT, exist_ok=True)
SEED, EPOCHS, LR = 0, 400, 1e-3; MARGIN, K_CONE, SCALE, RES = 0.10, 0.10, 0.70, 0.25
W_RAD, W_CONE, W_TOPO = 1.0, 1.0, 1.0
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fsha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
torch.manual_seed(SEED); np.random.seed(SEED)

# ---------- data ----------
dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').sort_values('element_id').reset_index(drop=True)
A = pd.read_csv(f'{W33}/clip_to_window.csv'); Wn = pd.read_csv(f'{W33}/windows.csv')
A = A[A.subset == 'development']; Wd = Wn[Wn.subset == 'development'].reset_index(drop=True)
pz = sorted(glob.glob(f'{R}/finegym_step28F_pca_*.npz'))[-1]
with np.load(pz) as z: MEAN, COMP = z['mean'].copy(), z['components'].copy()
def pca(X): Xn = normalize(X, axis=1).astype(np.float32); return normalize(((Xn - MEAN) @ COMP.T).astype(np.float32), axis=1).astype(np.float32)
Xc = pca(np.stack([torch.load(f'{ROOT}/features/finegym_vjepa2/{e}.pt', weights_only=True).float().numpy() for e in dev.element_id]))
Xw = pca(np.stack([torch.load(f'{EMW}/{w}.pt', weights_only=True).float().numpy() for w in Wd.window_id]))
widx = {w: i for i, w in enumerate(Wd.window_id)}
parent = np.array([widx[A.set_index('element_id').loc[e, 'window_id']] for e in dev.element_id])
train = dev.pilot_split.astype(str).str.lower().eq('train').values
print('clips', Xc.shape, 'windows', Xw.shape, 'train clips', train.sum())

# ---------- geometry ----------
def expmap(t):
    s = SCALE * t; n = s.norm(dim=-1, keepdim=True).clamp_min(1e-8); return torch.tanh(n) * s / n   # same radial squashing for both models
def poincare_dist(a, b):
    a2, b2 = a.pow(2).sum(-1), b.pow(2).sum(-1); d = (a - b).pow(2).sum(-1)
    return torch.acosh((1 + 2 * d / ((1 - a2) * (1 - b2)).clamp_min(1e-8)).clamp_min(1 + 1e-7))
def cone_angle_hyp(x, y):   # Ganea et al. 2018: angle at x between geodesic to y and radial direction
    xn, yn = x.norm(dim=-1).clamp_min(1e-8), y.norm(dim=-1); xy = (x * y).sum(-1); d = (x - y).norm(dim=-1).clamp_min(1e-8)
    num = xy * (1 + xn ** 2) - xn ** 2 * (1 + yn ** 2)
    den = xn * d * torch.sqrt((1 + xn ** 2 * yn ** 2 - 2 * xy).clamp_min(1e-8))
    return torch.acos((num / den).clamp(-1 + 1e-6, 1 - 1e-6))
def aperture_hyp(x): xn = x.norm(dim=-1).clamp_min(1e-6); return torch.asin((K_CONE * (1 - xn ** 2) / xn).clamp(-1 + 1e-6, 1 - 1e-6))
def cone_angle_euc(x, y):   # Euclidean entailment cone
    xn = x.norm(dim=-1).clamp_min(1e-8); d = (y - x); dn = d.norm(dim=-1).clamp_min(1e-8)
    return torch.acos(((d * x).sum(-1) / (dn * xn)).clamp(-1 + 1e-6, 1 - 1e-6))
def aperture_euc(x): xn = x.norm(dim=-1).clamp_min(1e-6); return torch.asin((K_CONE / xn).clamp(-1 + 1e-6, 1 - 1e-6))

class Head(nn.Module):
    def __init__(s):
        super().__init__(); s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        s.scale_c = nn.Parameter(torch.zeros(1)); s.scale_w = nn.Parameter(torch.zeros(1))   # learnable log-radius gain per input scale (no labels)
    def forward(s, x, is_window):
        t = x + RES * s.delta(x); g = torch.exp(s.scale_w if is_window else s.scale_c); return expmap(g * t)

def train_model(geometry):
    torch.manual_seed(SEED); m = Head(); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    Pc, Pw = torch.tensor(Xc[train]), torch.tensor(Xw); par = torch.tensor(parent[train])
    ref = Pc @ Pc.T; hist = []
    ang, ape = (cone_angle_hyp, aperture_hyp) if geometry == 'hyperbolic' else (cone_angle_euc, aperture_euc)
    for ep in range(EPOCHS):
        zc, zw = m(Pc, False), m(Pw, True); pw = zw[par]
        l_rad = F.relu(pw.norm(dim=-1) - zc.norm(dim=-1) + MARGIN).mean()          # window (general) closer to origin
        l_cone = F.relu(ang(pw, zc) - ape(pw)).mean()                               # clip inside its window's entailment cone
        u = F.normalize(zc, dim=-1); l_topo = (u @ u.T - ref).pow(2).mean()         # keep PCA structure (anti-collapse)
        loss = W_RAD * l_rad + W_CONE * l_cone + W_TOPO * l_topo
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if ep % 50 == 0 or ep == EPOCHS - 1:
            hist.append(dict(epoch=ep, loss=float(loss), radius=float(l_rad), cone=float(l_cone), topo=float(l_topo))); print(geometry, hist[-1], flush=True)
    m.eval(); return m, hist

# ---------- evaluation on DEVELOPMENT (labels used ONLY here) ----------
rows = [re.match(r'Clabel:\s*(\d+); set:\s*(\d+);', l).groups() for l in open(f'{ROOT}/data/finegym/categories/gym99_categories.txt') if l.strip()]
E2S = {int(c): int(s) for c, s in rows}
E = dev.element_class.astype(int).values; S = np.array([E2S[e] for e in E]); Ap = np.array([s if s < 10 else s // 10 for s in S]); vid = dev.video_id.values
L = np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(Ap[:, None] == Ap[None], 1, 0)))
def hns_lift(Sim, mask):
    out = []
    for i in np.where(mask)[0]:
        c = np.where((vid != vid[i]) & mask)[0]
        if len(c): out.append((L[i, c[np.argmax(Sim[i, c])]] - L[i, c].mean()) / 3)
    return float(np.mean(out))
def cos(Z): Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Z @ Z.T
val = ~train; res = {}
res['frozen_vjepa2_cosine'] = hns_lift(cos(np.stack([torch.load(f'{ROOT}/features/finegym_vjepa2/{e}.pt', weights_only=True).float().numpy() for e in dev.element_id])), val)
res['pca32_cosine'] = hns_lift(cos(Xc), val)
models, hists = {}, {}
for g in ['hyperbolic', 'euclidean']:
    m, h = train_model(g); models[g] = m; hists[g] = h
    with torch.no_grad():
        zc = m(torch.tensor(Xc), False); zw = m(torch.tensor(Xw), True)
    rc, rw = zc.norm(dim=-1).numpy(), zw.norm(dim=-1).numpy()
    Sim = (-poincare_dist(zc[:, None, :], zc[None, :, :]).numpy()) if g == 'hyperbolic' else (-torch.cdist(zc, zc).numpy())
    res[f'tch_{g}_native'] = hns_lift(Sim, val); res[f'tch_{g}_cosine'] = hns_lift(cos(zc.numpy()), val)
    from scipy.stats import spearmanr
    scale_lab = np.r_[np.zeros(len(rc)), np.ones(len(rw))]
    res[f'H1_{g}_spearman_radius_vs_scale'] = float(-spearmanr(np.r_[rc, rw], scale_lab).correlation)   # positive = windows nearer origin
    res[f'H1_{g}_frac_clip_outside_parent_val'] = float((rc[val] > rw[parent[val]]).mean())
    res[f'{g}_radius_range_clips'] = [float(rc.min()), float(rc.max())]
    ck = dict(state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()}, geometry=g,
              config=dict(SEED=SEED, EPOCHS=EPOCHS, LR=LR, MARGIN=MARGIN, K_CONE=K_CONE, SCALE=SCALE, RES=RES, W=[W_RAD, W_CONE, W_TOPO]),
              pca=os.path.basename(pz), labels_used_in_training=False, trained_on='development train videos only')
    p = f'{MOD}/finegym_step34_tch_{g}.pt'; assert not os.path.exists(p), 'checkpoint exists - do not overwrite'
    torch.save(ck, p + '.tmp'); os.replace(p + '.tmp', p); res[f'{g}_checkpoint_sha256'] = fsha(p)
print(json.dumps(res, indent=1))
json.dump(dict(stage='34', utc=now(), dev_validation_results=res, histories=hists, frozen=True,
               note='Models frozen. Test B to be scored ONCE in Step 35 with the frozen Phase 2 protocol + H1 metrics.'),
          open(f'{OUT}/step34_completion.json', 'w'), indent=2, default=str)
print('STEP 34 COMPLETE (models frozen)')
