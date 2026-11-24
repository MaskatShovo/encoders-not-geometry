# Step 36 (Plan v3) - EXPLORATORY duration-matched cross-video hierarchy lift on Tests A and B.
# No training. Frozen models are loaded read-only and their sha is checked. Writes a new results folder plus an embedding cache.
import os, re, json, glob, hashlib, datetime
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import normalize
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_step36_duration_matched_{RUN}'
CACHE = f'{ROOT}/features/cache_step36'; os.makedirs(CACHE, exist_ok=True)
SEED, NB, NN_ = 0, 2000, 200; TOLS = [0.25, 0.10, 0.50]   # primary first
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
assert not os.path.exists(LOCK), 'STOP: writer lock held: ' + open(LOCK).read()
json.dump(dict(agent='Claude Code', stage='36', run=RUN), open(LOCK, 'w')); os.makedirs(OUT)
try:
    rows = [re.match(r'Clabel:\s*(\d+); set:\s*(\d+);', l).groups() for l in open(f'{ROOT}/data/finegym/categories/gym99_categories.txt') if l.strip()]
    E2S = {int(c): int(s) for c, s in rows}
    with np.load(sorted(glob.glob(f'{R}/finegym_step28F_pca_*.npz'))[-1]) as z: MEAN, COMP = z['mean'].copy(), z['components'].copy()
    def expmap(t, sc=0.70): s = sc * t; n = s.norm(dim=-1, keepdim=True).clamp_min(1e-8); return torch.tanh(n) * s / n
    class G29(nn.Module):
        def __init__(s, g):
            super().__init__(); s.g = g; s.encoder_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.predictor_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        def encode(s, x): t = x + 0.25 * s.encoder_delta(x); return F.normalize(t, dim=-1) if s.g == 'euclidean' else expmap(t)
    class TCH(nn.Module):
        def __init__(s):
            super().__init__(); s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.scale_c = nn.Parameter(torch.zeros(1)); s.scale_w = nn.Parameter(torch.zeros(1))
        def forward(s, x): t = x + 0.25 * s.delta(x); return expmap(torch.exp(s.scale_c) * t)
    M = {}
    for g in ['euclidean', 'hyperbolic']:
        m = G29(g); m.load_state_dict(torch.load(sorted(glob.glob(f'{ROOT}/models/finegym_step29A_{g}_*.pt'))[-1], map_location='cpu', weights_only=True)['state_dict']); M['29A_' + g] = m.eval()
    c34 = json.load(open(f'{R}/finegym_step34_tch/step34_completion.json'))['dev_validation_results']
    for g in ['euclidean', 'hyperbolic']:
        p = f'{ROOT}/models/finegym_step34_tch_{g}.pt'; assert sha(p) == c34[f'{g}_checkpoint_sha256']
        m = TCH(); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=True)['state_dict']); M['TCH_' + g] = m.eval()
    def pois(z):
        z = z.double(); a2 = z.square().sum(1); sq = (z[:, None] - z[None]).square().sum(-1)
        return -(2 * torch.asinh(torch.sqrt((sq / ((1 - a2[:, None]) * (1 - a2[None])).clamp_min(1e-12)).clamp_min(1e-16)))).numpy()
    def cosm(Z): Z = np.asarray(Z, np.float64); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Z @ Z.T
    def reps(X, dur):
        Xn = normalize(X, axis=1).astype(np.float32); P = torch.tensor(normalize(((Xn - MEAN) @ COMP.T).astype(np.float32), axis=1).astype(np.float32))
        with torch.no_grad():
            out = {'frozen_vjepa2': cosm(Xn), 'pca32': cosm(P.numpy()), '29A_euclidean': cosm(M['29A_euclidean'].encode(P).numpy()),
                   '29A_hyperbolic': pois(M['29A_hyperbolic'].encode(P)), 'TCH_hyperbolic': pois(M['TCH_hyperbolic'](P))}
            zt = M['TCH_euclidean'](P).double(); out['TCH_euclidean'] = -torch.cdist(zt, zt).numpy()
        out['duration_only'] = -np.abs(dur[:, None] - dur[None]); return out
    def load(name, plan_csv, emb_dir):
        df = pd.read_csv(plan_csv).sort_values('element_id').reset_index(drop=True)
        cp = f'{CACHE}/{name}_vjepa2.npy'; ci = f'{CACHE}/{name}_element_ids.csv'
        if os.path.exists(cp) and pd.read_csv(ci).element_id.tolist() == df.element_id.tolist(): X = np.load(cp)
        else:
            X = np.stack([torch.load(f'{emb_dir}/{e}.pt', map_location='cpu', weights_only=True).float().numpy() for e in df.element_id])
            np.save(cp, X); df[['element_id']].to_csv(ci, index=False)
        if 'duration_seconds' not in df: df['duration_seconds'] = df.absolute_end - df.absolute_start
        df['element'] = df.element_class.astype(int); df['set'] = df.element.map(E2S); df['app'] = df['set'].map(lambda s: s if s < 10 else s // 10)
        return df, X
    rng = np.random.default_rng(SEED)
    def boot(v, x):
        u = np.unique(v); g = {k: x[v == k] for k in u}
        ms = [np.concatenate([g[k] for k in rng.choice(u, len(u))]).mean() for _ in range(NB)]
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    def lifts(Sim, df, tol):
        vid = df.video_id.values; d = df.duration_seconds.values.astype(float); E, S, A = df.element.values, df['set'].values, df.app.values
        L = np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 1, 0)))
        out = []
        for i in range(len(df)):
            c = np.where((vid != vid[i]) & (np.abs(np.log(d / d[i])) <= np.log(1 + tol)))[0]
            if len(c) == 0: continue
            j = c[np.argmax(Sim[i, c])]; out.append((i, vid[i], (L[i, j] - L[i, c].mean()) / 3))
        return pd.DataFrame(out, columns=['q', 'video', 'lift'])
    summary, pairs = [], []
    for name, plan, emb in [('testA', f'{R}/finegym_step30G_20261107T161150_889851Z/test_clip_plan.csv', f'{ROOT}/features/finegym_independent_test_vjepa2_step30I'),
                            ('testB', f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv', f'{ROOT}/features/finegym_test_B_vjepa2_step32d')]:
        df, X = load(name, plan, emb); RP = reps(X, df.duration_seconds.values.astype(float)); print(name, X.shape, flush=True)
        for tol in TOLS:
            Q = {k: lifts(S_, df, tol) for k, S_ in RP.items()}
            nulls = [lifts(cosm(np.random.default_rng(1000 + k).standard_normal((len(df), 64))), df, tol).lift.mean() for k in range(NN_ if tol == 0.25 else 20)]
            for k, q in Q.items():
                summary.append(dict(test=name, tol=tol, representation=k, n_queries=len(q), n_total=len(df), lift=round(q.lift.mean(), 4), ci95=boot(q.video.values, q.lift.values)))
            summary.append(dict(test=name, tol=tol, representation='random_null', n_queries=len(Q['pca32']), n_total=len(df), lift=round(float(np.mean(nulls)), 4),
                                ci95=[round(float(np.percentile(nulls, 2.5)), 4), round(float(np.percentile(nulls, 97.5)), 4)]))
            for a, b in [('frozen_vjepa2', 'pca32'), ('frozen_vjepa2', 'duration_only'), ('29A_hyperbolic', '29A_euclidean'), ('TCH_hyperbolic', 'TCH_euclidean'), ('TCH_hyperbolic', 'frozen_vjepa2')]:
                x = Q[a].set_index('q'); y = Q[b].set_index('q'); dd = (x.lift - y.lift)
                pairs.append(dict(test=name, tol=tol, a=a, b=b, mean_diff=round(float(dd.mean()), 4), ci95=boot(x.video.values, dd.values)))
            print(name, tol, 'done', flush=True)
    S_ = pd.DataFrame(summary); P_ = pd.DataFrame(pairs)
    S_.to_csv(f'{OUT}/step36_matched_lift.csv', index=False); P_.to_csv(f'{OUT}/step36_matched_pairs.csv', index=False)
    json.dump(dict(stage='36', run=RUN, status='COMPLETE', exploratory=True, tolerances=TOLS, primary_tol=0.25, note='post hoc analysis on spent test sets; no model selection'),
              open(f'{OUT}/step36_completion.json', 'w'), indent=2)
    pd.set_option('display.width', 200)
    print(S_[S_.tol == 0.25].to_string()); print(P_.to_string()); print('STEP 36 COMPLETE', OUT)
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get('run') == RUN: os.remove(LOCK); print('lock released')
