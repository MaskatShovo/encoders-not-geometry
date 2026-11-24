# Step 39a: synthetic hierarchy depth/width x embedding dimension (see GATH_JEPA_Step39a_PREREGISTRATION.md).
# Runs on CPU. Writes a CSV of per-cell results to OUT (default: current dir).
import sys, itertools, time, numpy as np, pandas as pd, torch, torch.nn as nn
torch.set_default_dtype(torch.float64)
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
BS, LS, DS, SEEDS = ([3], [2], [2, 32], [0]) if QUICK else ([3, 6], [2, 3, 4, 6], [2, 32], [0, 1, 2])
EPOCHS = 30 if QUICK else 300; NOISE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; RES, PSC, TAU0, LR, WD = 0.25, 0.70, 0.1, 1e-3, 1e-4

def make_tree(b, L, seed=0):
    rng = np.random.default_rng(seed); nleaf = b ** L
    leaves = rng.choice(nleaf, min(nleaf, 256), replace=False)
    paths = np.array([[(lf // b ** (L - 1 - k)) for k in range(L)] for lf in leaves])   # node id at each level = prefix index
    vec = {}
    def v(level, idx):
        if (level, idx) not in vec: vec[(level, idx)] = rng.standard_normal(32) / np.sqrt(32 * L)
        return vec[(level, idx)]
    X, P = [], []
    for p in paths:
        base = sum(v(k, p[k]) for k in range(L))
        for _ in range(4): x = base + NOISE * rng.standard_normal(32) / np.sqrt(32); X.append(x / np.linalg.norm(x)); P.append(p)
    X, P = np.array(X), np.array(P); idx = np.arange(len(X)); tr = (idx % 4) < 2
    return X, P, tr

def lca_depth(P):  # number of shared leading levels
    eq = (P[:, None, :] == P[None, :, :]); return np.cumprod(eq, axis=2).sum(2)

def expmap(t):
    s = PSC * t; n = s.norm(dim=-1, keepdim=True).clamp_min(1e-8); u = torch.tanh(n) * s / n
    return u * torch.clamp((1 - 1e-5) / u.norm(dim=-1, keepdim=True), max=1.0)

class Head(nn.Module):
    def __init__(s, geom, D):
        super().__init__(); s.geom, s.D = geom, D
        s.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, D)); s.proj = None if D == 32 else nn.Linear(32, D, bias=False)
        s.logt = nn.Parameter(torch.tensor([np.log(TAU0)]))
    def forward(s, x):
        z = (x if s.proj is None else s.proj(x)) + RES * s.mlp(x); return expmap(z) if s.geom == 'hyperbolic' else z
    def dist(s, z):
        sq = (z[:, None] - z[None]).square().sum(-1)
        if s.geom == 'euclidean': return torch.sqrt(sq.clamp_min(1e-12))
        a2 = z.square().sum(1); return 2 * torch.asinh(torch.sqrt((sq / ((1 - a2[:, None]) * (1 - a2[None])).clamp_min(1e-12)).clamp_min(1e-12)))

def lift(S, A, L):
    n = len(S); S = S.copy(); np.fill_diagonal(S, -np.inf); j = S.argmax(1)
    sc = A / L; off = ~np.eye(n, dtype=bool); return float(np.mean(sc[np.arange(n), j] - (sc * off).sum(1) / (n - 1)))

rows = []; t0 = time.time()
for b, L in itertools.product(BS, LS):
    X, P, tr = make_tree(b, L); A = lca_depth(P)
    Xtr, Xte = torch.tensor(X[tr]), torch.tensor(X[~tr]); Atr, Ate = A[np.ix_(tr, tr)], A[np.ix_(~tr, ~tr)]
    n = len(Xtr); eye = torch.eye(n, dtype=torch.bool)
    target = torch.softmax(torch.tensor(-2.0 * (L - Atr)).masked_fill(eye, -np.inf), 1)
    Xn = X[~tr]; base = lift(Xn @ Xn.T, Ate, L)
    for D, seed in itertools.product(DS, SEEDS):
        res = {}
        for g in ['euclidean', 'hyperbolic']:
            torch.manual_seed(seed); m = Head(g, D); opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
            for _ in range(EPOCHS):
                logq = torch.log_softmax((-m.dist(m(Xtr)) / m.logt.exp()).masked_fill(eye, -np.inf), 1)
                loss = -(target * logq.masked_fill(eye, 0)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): res[g] = lift(-m.dist(m(Xte)).numpy(), Ate, L)
        rows.append(dict(b=b, L=L, D=D, seed=seed, n_points=len(X), input_cosine=round(base, 4), euc=round(res['euclidean'], 4),
                         hyp=round(res['hyperbolic'], 4), hyp_minus_euc=round(res['hyperbolic'] - res['euclidean'], 4)))
        print(rows[-1], f'{time.time() - t0:.0f}s', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/step39a_results.csv', index=False)
G = R.groupby(['b', 'L', 'D']).agg(input_cosine=('input_cosine', 'first'), euc=('euc', 'mean'), hyp=('hyp', 'mean'),
                                     diff_mean=('hyp_minus_euc', 'mean'), diff_min=('hyp_minus_euc', 'min'), diff_max=('hyp_minus_euc', 'max')).round(4).reset_index()
G['hyp_advantage'] = R.groupby(['b', 'L', 'D']).hyp_minus_euc.apply(lambda d: bool((d > 0.02).all())).values
G.to_csv(f'{OUT}/step39a_summary.csv', index=False); pd.set_option('display.width', 200); print(G.to_string())
