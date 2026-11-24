# Step 38 (Plan v3): supervised ORACLE heads, hyperbolic vs Euclidean, trained on dev-train only, scored ONCE on sealed Test C.
# Follows GATH_JEPA_Step38_PREREGISTRATION.md (sha256 checked below). No hyperparameter search, no early stopping, no re-runs.
import os, re, json, glob, hashlib, datetime
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import normalize
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
PREREG = f'{ROOT}/claude_workspace/GATH_JEPA_Step38_PREREGISTRATION.md'; PREREG_SHA = '9fc12a3cf163344e23cae5c176b92c55e735fc6dc30b00b0f7b7a1d1f52ae7b9'
C36 = f'{ROOT}/features/cache_step36'; D38A = f'{R}/finegym_step38a_testC'
RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_step38_oracle_{RUN}'
SEEDS, EPOCHS, LR, WD, RES, PSC, TAU0 = [0, 1, 2, 3, 4], 300, 1e-3, 1e-4, 0.25, 0.70, 0.1
NB, NN_ = 2000, 200
torch.set_default_dtype(torch.float64)
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
# ---------------- integrity preflight ----------------
assert sha(PREREG) == PREREG_SHA, 'pre-registration changed'
c38a = json.load(open(f'{D38A}/step38a_completion.json')); print('38a completion:', {k: c38a.get(k) for k in ['status', 'sealed_before_step38_training']})
assert str(c38a.get('status')).upper() == 'SEALED' and c38a.get('sealed_before_step38_training') is True
# (re-run safety) Step 38 models are retrained deterministically; integrity rests on the completion check below
assert not glob.glob(f'{R}/finegym_step38_oracle_*/step38_completion.json'), 'Test C already scored once'
fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, json.dumps(dict(agent='Claude Code', stage='38', run=RUN, acquired_utc=now())).encode()); os.close(fd)
os.makedirs(OUT)
try:
    rows = [re.match(r'Clabel:\s*(\d+); set:\s*(\d+);', l).groups() for l in open(f'{ROOT}/data/finegym/categories/gym99_categories.txt') if l.strip()]
    E2S = {int(c): int(s) for c, s in rows}
    def labels(df):
        df = df.copy(); df['element'] = df.element_class.astype(int); df['set'] = df.element.map(E2S); assert df['set'].notna().all()
        df['app'] = df['set'].map(lambda s: s if s < 10 else s // 10); return df.reset_index(drop=True)
    with np.load(sorted(glob.glob(f'{R}/finegym_step28F_pca_*.npz'))[-1]) as z: MEAN, COMP = z['mean'].copy(), z['components'].copy()
    def pca(X): Xn = normalize(np.asarray(X, np.float64), axis=1); return normalize((Xn - MEAN) @ COMP.T, axis=1), Xn
    # ---------------- data ----------------
    dev = labels(pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').sort_values('element_id'))
    cp, ci = f'{C36}/dev_vjepa2.npy', f'{C36}/dev_element_ids.csv'
    if os.path.exists(cp) and pd.read_csv(ci).element_id.tolist() == dev.element_id.tolist(): Xd = np.load(cp)
    else:
        ld = lambda e: torch.load(f'{ROOT}/features/finegym_vjepa2/{e}.pt', map_location='cpu', weights_only=True).float().numpy()
        with ThreadPoolExecutor(16) as ex: Xd = np.stack(list(ex.map(ld, dev.element_id)))
        np.save(cp, Xd); dev[['element_id']].to_csv(ci, index=False)
    assert Xd.shape == (len(dev), 1024)
    tr = dev.pilot_split.astype(str).str.lower().eq('train').values
    print('dev', len(dev), 'train', int(tr.sum()), 'apparatus in dev-train', sorted(dev[tr].app.unique()), flush=True)
    planC = f'{D38A}/test_C_clip_plan.csv'; assert sha(planC) == c38a['plan_sha256']
    test = labels(pd.read_csv(planC).sort_values('element_id'))
    assert pd.read_csv(f'{C36}/testC_element_ids.csv').element_id.tolist() == test.element_id.tolist()
    Xt = np.load(f'{C36}/testC_vjepa2.npy'); assert Xt.shape == (len(test), 1024) == (1331, 1024)
    # ---------------- models ----------------
    def expmap(t):
        s = PSC * t; n = s.norm(dim=-1, keepdim=True).clamp_min(1e-8); u = torch.tanh(n) * s / n
        un = u.norm(dim=-1, keepdim=True); return u * torch.clamp((1 - 1e-5) / un, max=1.0)
    class Oracle(nn.Module):
        def __init__(s, geom):
            super().__init__(); s.geom = geom
            s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.logt = nn.Parameter(torch.tensor([np.log(TAU0)]))
        def forward(s, x): z = x + RES * s.delta(x); return expmap(z) if s.geom == 'hyperbolic' else z
        def dist(s, z):
            sq = (z[:, None] - z[None]).square().sum(-1)
            if s.geom == 'euclidean': return torch.sqrt(sq.clamp_min(1e-12))
            a2 = z.square().sum(1); return 2 * torch.asinh(torch.sqrt((sq / ((1 - a2[:, None]) * (1 - a2[None])).clamp_min(1e-12)).clamp_min(1e-12)))
    def tree(df):
        E, S, A = df.element.values, df['set'].values, df.app.values
        return np.where(E[:, None] == E[None], 0, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 4, 6))).astype(float)
    Ptr = torch.tensor(pca(Xd[tr])[0]); Ttr = torch.tensor(tree(dev[tr])); n = len(Ptr); eye = torch.eye(n, dtype=torch.bool)
    target = torch.softmax((-Ttr).masked_fill(eye, -np.inf), 1)
    def train(geom, seed):
        torch.manual_seed(seed); m = Oracle(geom); opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD); hist = []
        for ep in range(EPOCHS):
            D = m.dist(m(Ptr)); logq = torch.log_softmax((-D / m.logt.exp()).masked_fill(eye, -np.inf), 1)
            loss = -(target * logq.masked_fill(eye, 0)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
            assert torch.isfinite(loss); hist.append(float(loss))
        return m.eval(), hist
    MODELS, TRAINLOG = {}, []
    for seed in SEEDS:
        for g in ['euclidean', 'hyperbolic']:
            m, h = train(g, seed); p = f'{ROOT}/models/finegym_step38_oracle_{g}_seed{seed}.pt'
            torch.save(dict(state_dict=m.state_dict(), geometry=g, seed=seed, epochs=EPOCHS, prereg_sha256=PREREG_SHA), p)
            MODELS[(g, seed)] = m; TRAINLOG.append(dict(geometry=g, seed=seed, loss_first=h[0], loss_last=h[-1], tau=float(m.logt.exp()), sha256=sha(p)))
            print('trained', g, seed, 'loss', round(h[0], 4), '->', round(h[-1], 4), 'tau', round(float(m.logt.exp()), 4), flush=True)
    pd.DataFrame(TRAINLOG).to_csv(f'{OUT}/step38_training_log.csv', index=False)
    # ---------------- metrics (frozen protocol) ----------------
    def cosm(Z): Z = np.asarray(Z, np.float64); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Z @ Z.T
    def oracle_sims(m, P):
        with torch.no_grad(): return -m.dist(m(torch.tensor(P))).numpy()
    rng = np.random.default_rng(0)
    def boot(v, x):
        u = np.unique(v); g = {k: x[v == k] for k in u}
        ms = [np.concatenate([g[k] for k in rng.choice(u, len(u))]).mean() for _ in range(NB)]
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    def lifts(Sim, df, tol=None):
        vid = df.video_id.values; d = df.duration_seconds.values.astype(float); E, S, A = df.element.values, df['set'].values, df.app.values
        L = np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 1, 0))); out = []
        for i in range(len(df)):
            msk = vid != vid[i]
            if tol: msk &= np.abs(np.log(d / d[i])) <= np.log(1 + tol)
            c = np.where(msk)[0]
            if len(c): j = c[np.argmax(Sim[i, c])]; out.append((i, vid[i], (L[i, j] - L[i, c].mean()) / 3, int(E[j] == E[i]), int(S[j] == S[i]), int(A[j] == A[i])))
        return pd.DataFrame(out, columns=['q', 'video', 'lift', 'elem_hit', 'set_hit', 'app_hit']).set_index('q')
    # dev-val sanity report (no selection)
    va = ~tr; dva = dev[va].reset_index(drop=True); Pva = pca(Xd[va])[0]; sanity = {}
    if dva.video_id.nunique() > 1:
        sanity['pca32'] = round(lifts(cosm(Pva), dva).lift.mean(), 4)
        for g in ['euclidean', 'hyperbolic']:
            sanity['oracle_' + g] = round(float(np.mean([lifts(oracle_sims(MODELS[(g, s)], Pva), dva).lift.mean() for s in SEEDS])), 4)
    print('dev-val sanity (report only):', sanity, flush=True)
    # ---------------- Test C: single scoring ----------------
    Pt, Xtn = pca(Xt); dur = test.duration_seconds.values.astype(float)
    def expmap29(t, sc=0.70): s = sc * t; nn_ = s.norm(dim=-1, keepdim=True).clamp_min(1e-8); return torch.tanh(nn_) * s / nn_
    def pois(z): z = z.double(); a2 = z.square().sum(1); sq = (z[:, None] - z[None]).square().sum(-1); return -(2 * torch.asinh(torch.sqrt((sq / ((1 - a2[:, None]) * (1 - a2[None])).clamp_min(1e-12)).clamp_min(1e-16)))).numpy()
    class G29(nn.Module):
        def __init__(s, g): super().__init__(); s.g = g; s.encoder_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.predictor_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        def encode(s, x): t = x + 0.25 * s.encoder_delta(x); return F.normalize(t, dim=-1) if s.g == 'euclidean' else expmap29(t)
    class TCH(nn.Module):
        def __init__(s): super().__init__(); s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); s.scale_c = nn.Parameter(torch.zeros(1)); s.scale_w = nn.Parameter(torch.zeros(1))
        def forward(s, x): t = x + 0.25 * s.delta(x); return expmap29(torch.exp(s.scale_c) * t)
    PT = torch.tensor(Pt); SIM = {}
    with torch.no_grad():
        for g in ['euclidean', 'hyperbolic']:
            m = G29(g); m.load_state_dict({k: v.double() for k, v in torch.load(sorted(glob.glob(f'{ROOT}/models/finegym_step29A_{g}_*.pt'))[-1], map_location='cpu', weights_only=True)['state_dict'].items()}); m.eval()
            SIM['step29A_' + g] = cosm(m.encode(PT).numpy()) if g == 'euclidean' else pois(m.encode(PT))
            t = TCH(); t.load_state_dict({k: v.double() for k, v in torch.load(f'{ROOT}/models/finegym_step34_tch_{g}.pt', map_location='cpu', weights_only=True)['state_dict'].items()}); t.eval()
            zt = t(PT); SIM['TCH_' + g] = pois(zt) if g == 'hyperbolic' else -torch.cdist(zt, zt).numpy()
    SIM.update({'frozen_vjepa2': cosm(Xtn), 'pca32': cosm(Pt), 'duration_only': -np.abs(dur[:, None] - dur[None])})
    devapps = set(dev[tr].app.unique()); in_dev = test.app.isin(devapps).values
    summary, pairs, perseed = [], [], []
    for pool, tol in [('unmatched', None), ('duration_matched_25', 0.25)]:
        Q = {k: lifts(s_, test, tol) for k, s_ in SIM.items()}
        for g in ['euclidean', 'hyperbolic']:
            qs = [lifts(oracle_sims(MODELS[(g, s)], Pt), test, tol) for s in SEEDS]
            for s, q in zip(SEEDS, qs): perseed.append(dict(pool=pool, geometry=g, seed=s, lift=round(q.lift.mean(), 4)))
            avg = qs[0].copy()
            for c in ['lift', 'elem_hit', 'set_hit', 'app_hit']: avg[c] = np.mean([q[c].values for q in qs], 0)
            Q['oracle_' + g] = avg
        nulls = [lifts(cosm(np.random.default_rng(1000 + k).standard_normal((len(test), 64))), test, tol).lift.mean() for k in range(NN_)]
        for k, q in Q.items():
            sub = q.index.map(lambda i: in_dev[i]).values.astype(bool)
            summary.append(dict(pool=pool, representation=k, n=len(q), lift=round(q.lift.mean(), 4), ci95=boot(q.video.values, q.lift.values),
                                elem_top1=round(q.elem_hit.mean(), 4), set_top1=round(q.set_hit.mean(), 4), app_top1=round(q.app_hit.mean(), 4),
                                lift_dev_apparatus=round(q.lift[sub].mean(), 4) if sub.any() else None, n_dev_apparatus=int(sub.sum()),
                                lift_unseen_apparatus=round(q.lift[~sub].mean(), 4) if (~sub).any() else None, n_unseen_apparatus=int((~sub).sum())))
        summary.append(dict(pool=pool, representation='random_null_x200', n=len(Q['pca32']), lift=round(float(np.mean(nulls)), 4),
                            ci95=[round(float(np.percentile(nulls, 2.5)), 4), round(float(np.percentile(nulls, 97.5)), 4)]))
        for a, b, role in [('oracle_hyperbolic', 'oracle_euclidean', 'PRIMARY' if tol is None else 'secondary'), ('oracle_hyperbolic', 'frozen_vjepa2', 'secondary'),
                           ('oracle_euclidean', 'frozen_vjepa2', 'secondary'), ('oracle_hyperbolic', 'pca32', 'secondary'), ('oracle_euclidean', 'pca32', 'secondary'),
                           ('frozen_vjepa2', 'duration_only', 'secondary'), ('TCH_hyperbolic', 'TCH_euclidean', 'secondary'), ('step29A_hyperbolic', 'step29A_euclidean', 'secondary')]:
            x, y = Q[a], Q[b].loc[Q[a].index]; dd = (x.lift - y.lift).values
            pairs.append(dict(pool=pool, role=role, a=a, b=b, mean_diff=round(float(dd.mean()), 4), ci95=boot(x.video.values, dd)))
        print(pool, 'scored', flush=True)
    S_, P_, PS = pd.DataFrame(summary), pd.DataFrame(pairs), pd.DataFrame(perseed)
    S_.to_csv(f'{OUT}/step38_lift.csv', index=False); P_.to_csv(f'{OUT}/step38_pairs.csv', index=False); PS.to_csv(f'{OUT}/step38_per_seed.csv', index=False)
    pr = P_[(P_.role == 'PRIMARY')].iloc[0]; lo, hi = pr.ci95
    verdict = ('hyperbolic better' if lo > 0 else 'euclidean better' if hi < 0 else 'practically equivalent (CI within +-0.03)' if (lo >= -0.03 and hi <= 0.03) else 'inconclusive')
    json.dump(dict(stage='38', run=RUN, status='COMPLETE', test_C_scored_once=True, prereg_sha256=PREREG_SHA, test_C_plan_sha256=sha(planC),
                   test_C_lock_sha256=sha(f'{D38A}/test_C_lock.csv'), primary=dict(pr), verdict=verdict, dev_val_sanity=sanity,
                   dev_train_apparatus=sorted(int(a) for a in devapps), training=TRAINLOG), open(f'{OUT}/step38_completion.json', 'w'), indent=2, default=str)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(S_.to_string()); print(P_.to_string()); print(PS.pivot_table(index=['pool', 'seed'], columns='geometry', values='lift').to_string())
    print('PRIMARY', dict(pr)); print('VERDICT', verdict); print('STEP 38 COMPLETE', OUT)
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get('run') == RUN: os.remove(LOCK); print('lock released')
