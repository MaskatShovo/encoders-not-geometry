# =====================================================================
# GATH-JEPA Step 31 - SINGLE locked independent-test evaluation
# Agent: Claude Code. Coordinator: Maskat Ibne Wahid. Works in the PRIVATE copy GATH_JEPA_personal.
# STAGE="gate": verify hashes + reproduce OLD development results with the saved models
#               (frozen 33/77, PCA 32/77, 29A Euclid 32/77, 29A hyp geodesic 31/77, hyp cosine 33/77).
#               Also re-computes the Phase 2 dev table with the CORRECT Step 28F PCA preprocessing (erratum).
# STAGE="test": only if gate PASSES - score the 835 locked test clips ONCE with the frozen protocol.
# No training. No tuning. Models/PCA loaded read-only.
# =====================================================================
import os, re, json, glob, hashlib, datetime
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import normalize

STAGE = globals().get("STAGE", "gate"); SRC = globals().get("SRC", "")
AGENT = "Claude Code (claude-opus-5-5)"
MOUNT = "/content/gdrive_verified"; ROOT = f"{MOUNT}/MyDrive/GATH_JEPA_personal"
if not os.path.isdir(ROOT):
    from google.colab import drive; drive.mount(MOUNT)
assert os.path.isdir(f"{ROOT}/results"), "GATH_JEPA_personal not mounted"
def P(p): return p.replace("/MyDrive/GATH_JEPA/", "/MyDrive/GATH_JEPA_personal/")   # old absolute paths -> private copy
RES = f"{ROOT}/results"; LOCK = f"{RES}/GATH_JEPA_ACTIVE_WRITER.lock"
D30G = f"{RES}/finegym_step30G_20261107T161150_889851Z"
D30I = f"{RES}/finegym_step30I_20261109T183148Z"
D2 = f"{RES}/finegym_phase2_dev_20261109T190206Z"
PROTO_SHA = "eaac13a6c84b70e6c808796cd03a016f6c2d24ca0356026e307f8ab8e132807c"
DEV_TS = f"{RES}/finegym_expanded_corrected_timestamps.csv"
DEV_EMB = f"{ROOT}/features/finegym_vjepa2"; TEST_EMB = f"{ROOT}/features/finegym_independent_test_vjepa2_step30I"
CAT = f"{ROOT}/data/finegym/categories"
RESIDUAL, PSCALE = 0.25, 0.70
SEED, N_BOOT, N_NULL = 0, 2000, 200
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def atext(p, t): open(p + ".tmp", "w").write(t); os.replace(p + ".tmp", p)
def ajson(p, o): atext(p, json.dumps(o, indent=2, default=str))

# ---------------- lock + run dir ----------------
RUN = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
if os.path.exists(LOCK): raise SystemExit("STOP: writer lock held: " + open(LOCK).read())
fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
os.write(fd, json.dumps(dict(agent=AGENT, stage="35", run=RUN, acquired_utc=now())).encode()); os.close(fd)
REP = f"{RES}/finegym_step35_testB_{RUN}"; os.makedirs(REP, exist_ok=True)
if SRC: atext(f"{REP}/step31_code.py", SRC)
print("STAGE", STAGE, "RUN", RUN, "\nREP", REP)

try:
    # ---------------- preflight ----------------
    proto = json.load(open(f"{D2}/phase2_protocol_FROZEN.json"))
    comp30G = json.load(open(f"{D30G}/step30G_completion.json"))
    chk = {"protocol_sha256": sha(f"{D2}/phase2_protocol_FROZEN.json") == PROTO_SHA,
           "plan_sha256": sha(f"{D30G}/test_clip_plan.csv") == comp30G["plan_sha256"],
           "query_sha256": sha(f"{D30G}/frozen_query_candidates.json") == comp30G["query_manifest_sha256"],
           "step30I_complete": json.load(open(f"{D30I}/step30I_completion.json"))["status"] == "COMPLETE"}
    for k, v in proto["category_files"].items(): chk[f"cat::{k}"] = sha(f"{CAT}/{k}") == v["sha256"]
    pz = sorted(glob.glob(f"{RES}/finegym_step28F_pca_*.npz"))[-1]; chk["pca_sha256"] = sha(pz) == proto["pca_sha256"]
    print(json.dumps(chk, indent=1)); assert all(chk.values()), "PREFLIGHT FAILED"

    rows = [re.match(r"Clabel:\s*(\d+); set:\s*(\d+);", l).groups() for l in open(f"{CAT}/gym99_categories.txt") if l.strip()]
    E2S = {int(c): int(s) for c, s in rows}
    def app(s): return {1: "VT", 2: "FX", 3: "BB", 4: "UB"}[s if s < 10 else s // 10]
    with np.load(pz, allow_pickle=False) as z: PCA_MEAN, PCA_COMP = z["mean"].copy(), z["components"].copy()

    # ---------------- exact Step 29A model ----------------
    def expmap(t):
        s = PSCALE * t; n = torch.linalg.vector_norm(s, dim=-1, keepdim=True).clamp_min(1e-8)
        return torch.tanh(n) * s / n
    class PCAResidualGeometry(nn.Module):
        def __init__(self, geometry):
            super().__init__(); self.geometry = geometry
            self.encoder_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
            self.predictor_delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        def tangent(self, x): return x + RESIDUAL * self.encoder_delta(x)
        def map(self, t): return F.normalize(t, dim=-1) if self.geometry == "euclidean" else expmap(t)
        def encode(self, x): return self.map(self.tangent(x))
    models = {}
    for g in ["euclidean", "hyperbolic"]:
        cp = sorted(glob.glob(f"{ROOT}/models/finegym_step29A_{g}_*.pt"))[-1]
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        assert ck["geometry"] == g and abs(ck["poincare_scale"] - PSCALE) < 1e-9 and abs(ck["residual_scale"] - RESIDUAL) < 1e-9
        m = PCAResidualGeometry(g); m.load_state_dict(ck["state_dict"], strict=True); m.eval()
        models[g] = m; print("loaded", os.path.basename(cp), "sha", sha(cp)[:16])

    def poincare_scores(z):
        z = z.double(); a2 = z.square().sum(1); sq = (z[:, None, :] - z[None, :, :]).square().sum(-1)
        den = ((1 - a2[:, None]) * (1 - a2[None, :])).clamp_min(1e-12)
        return -(2 * torch.asinh(torch.sqrt((sq / den).clamp_min(1e-16)))).numpy()
    def cosm(Z):
        Z = np.asarray(Z, dtype=np.float64); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Z @ Z.T
    def representations(X, dur):
        Xn = normalize(X, axis=1).astype(np.float32)
        Pz = normalize(((Xn - PCA_MEAN) @ PCA_COMP.T).astype(np.float32), axis=1).astype(np.float32)
        Pt = torch.tensor(Pz)
        with torch.inference_mode():
            ze = models["euclidean"].encode(Pt); zh = models["hyperbolic"].encode(Pt)
        assert bool((zh.norm(dim=1) < 1).all())
        return {"frozen_vjepa2_cosine": cosm(Xn), "pca32_cosine": cosm(Pz),
                "step29A_euclidean_cosine": cosm(ze.numpy()), "step29A_hyperbolic_geodesic": poincare_scores(zh),
                "step29A_hyperbolic_cosine_ablation": cosm(zh.numpy()),
                "duration_only_control": -np.abs(dur[:, None] - dur[None, :])}, zh.norm(dim=1).numpy()

    # ---------------- metrics (frozen protocol) ----------------
    def build(df):
        df = df.copy(); df["element"] = df.element_class.astype(int); df["set"] = df.element.map(E2S)
        assert df["set"].notna().all(); df["apparatus"] = df["set"].map(app); return df.reset_index(drop=True)
    def sibling_top1(Sim, df):   # Step 26AH/29A/30G within-parent-event protocol, strict >
        out = []; lab = df.element.values
        for (v, pe), g in df.groupby(["video_id", "parent_event_id"]):
            idx = g.index.to_numpy()
            for q in idx:
                c = idx[idx != q]; pos = c[lab[c] == lab[q]]; sib = c[lab[c] != lab[q]]
                if len(pos) == 0 or len(sib) == 0: continue
                out.append(dict(q=int(q), element_id=df.element_id[q], video=v,
                                correct=int(Sim[q, pos].max() > Sim[q, sib].max()), chance=len(pos) / len(c)))
        return pd.DataFrame(out)
    def hns(Sim, df, mode):
        vid, rout = df.video_id.values, df.parent_event_id.values
        E, S, A = df.element.values, df["set"].values, df.apparatus.values
        L = (np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 1, 0))))
        out = []
        for i in range(len(df)):
            m = (vid != vid[i]) if mode == "cross_video" else ((vid == vid[i]) & (rout != rout[i]))
            m = m.copy(); m[i] = False; c = np.where(m)[0]
            if len(c) == 0: continue
            j = c[np.argmax(Sim[i, c])]
            out.append(dict(q=i, video=vid[i], score=L[i, j], chance=L[i, c].mean(), elem_hit=int(E[j] == E[i]),
                            set_hit=int(S[j] == S[i]), app_hit=int(A[j] == A[i]), has_elem=int((E[c] == E[i]).any())))
        q = pd.DataFrame(out); q["lift"] = (q.score - q.chance) / 3; return q
    rng = np.random.default_rng(SEED)
    def boot(df, col):
        vids = df.video.unique(); g = {v: df[df.video == v][col].values for v in vids}
        ms = [np.concatenate([g[v] for v in rng.choice(vids, len(vids))]).mean() for _ in range(N_BOOT)]
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    def full_report(reps, df, tag):
        rows, qrows = [], []
        for mode in ["cross_video", "cross_routine_same_video"]:
            for name, Sim in reps.items():
                q = hns(Sim, df, mode); pv = q.groupby("video").lift.mean()
                rows.append(dict(set=tag, pool=mode, representation=name, n=len(q), HNS=q.score.mean() / 3,
                                 chance=q.chance.mean() / 3, lift=q.lift.mean(), lift_ci95=boot(q, "lift"),
                                 video_macro_lift=pv.mean(), per_video_lift=pv.round(4).to_dict(),
                                 elem_top1=q[q.has_elem == 1].elem_hit.mean(), set_top1=q.set_hit.mean(),
                                 app_top1=q.app_hit.mean()))
                q["representation"] = name; q["pool"] = mode; qrows.append(q)
            nulls = []
            for k in range(N_NULL):
                qn = hns(cosm(np.random.default_rng(1000 + k).standard_normal((len(df), 1024))), df, mode); nulls.append(qn.lift.mean())
            rows.append(dict(set=tag, pool=mode, representation=f"random_null_x{N_NULL}", lift=float(np.mean(nulls)),
                             lift_ci95=[float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))]))
        return pd.DataFrame(rows), pd.concat(qrows)
    def paired(qtab, a, b):
        x = qtab[(qtab.pool == "cross_video") & (qtab.representation == a)].set_index("q")
        y = qtab[(qtab.pool == "cross_video") & (qtab.representation == b)].set_index("q")
        d = pd.DataFrame(dict(video=x.video, diff=x.lift - y.lift))
        return dict(a=a, b=b, mean_diff=float(d["diff"].mean()), ci95_video_bootstrap=boot(d, "diff"),
                    per_video=d.groupby("video")["diff"].mean().round(4).to_dict())


    # ================= STEP 35: single Test B evaluation =================
    assert not glob.glob(f"{RES}/finegym_step35_testB_*/step35_completion.json"), "Test B already scored once"
    c34 = json.load(open(f"{RES}/finegym_step34_tch/step34_completion.json"))
    W33 = f"{RES}/finegym_step33_context_windows"
    assert json.load(open(f"{W33}/step33_completion.json"))["acceptance"]["PASS"]
    planB = pd.read_csv(f"{RES}/finegym_step32b_testB_plan/test_B_clip_plan.csv").sort_values("element_id")
    assert hashlib.sha256(open(f"{RES}/finegym_step32b_testB_plan/test_B_clip_plan.csv","rb").read()).hexdigest() == "0008581695678172c1b92942e6561123db4d881426e71c18fc10132cb35df980"
    test = build(planB)
    Xt = torch.stack([torch.load(f"{ROOT}/features/finegym_test_B_vjepa2_step32d/{e}.pt", map_location="cpu", weights_only=True).float() for e in test.element_id]).numpy()
    assert Xt.shape == (1112, 1024)
    reps, radii29 = representations(Xt, test.duration_seconds.values.astype(float))
    # ---- frozen TCH models ----
    class Head(nn.Module):
        def __init__(s):
            super().__init__(); s.delta = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
            s.scale_c = nn.Parameter(torch.zeros(1)); s.scale_w = nn.Parameter(torch.zeros(1))
        def forward(s, x, is_window):
            t = x + 0.25 * s.delta(x); g = torch.exp(s.scale_w if is_window else s.scale_c)
            v = 0.70 * (g * t); n = v.norm(dim=-1, keepdim=True).clamp_min(1e-8); return torch.tanh(n) * v / n
    Xn = normalize(Xt, axis=1).astype(np.float32); Pz = torch.tensor(normalize(((Xn - PCA_MEAN) @ PCA_COMP.T).astype(np.float32), axis=1).astype(np.float32))
    Wn = pd.read_csv(f"{W33}/windows.csv"); Wb = Wn[Wn.subset == "test_B"].reset_index(drop=True)
    Aw = pd.read_csv(f"{W33}/clip_to_window.csv").set_index("element_id")
    Xw = torch.stack([torch.load(f"{ROOT}/features/finegym_context32_vjepa2_step33/{w}.pt", weights_only=True).float() for w in Wb.window_id]).numpy()
    Pw = torch.tensor(normalize(((normalize(Xw, axis=1) - PCA_MEAN) @ PCA_COMP.T).astype(np.float32), axis=1).astype(np.float32))
    widx = {w: i for i, w in enumerate(Wb.window_id)}; par = np.array([widx[Aw.loc[e, "window_id"]] for e in test.element_id])
    H1 = {}
    from scipy.stats import spearmanr
    for g in ["hyperbolic", "euclidean"]:
        p = f"{ROOT}/models/finegym_step34_tch_{g}.pt"
        assert sha(p) == c34["dev_validation_results"][f"{g}_checkpoint_sha256"], "TCH checkpoint changed"
        ck = torch.load(p, map_location="cpu", weights_only=True); m = Head(); m.load_state_dict(ck["state_dict"], strict=True); m.eval()
        with torch.no_grad(): zc = m(Pz, False); zw = m(Pw, True)
        if g == "hyperbolic": reps["tch_hyperbolic_geodesic"] = poincare_scores(zc)
        else: reps["tch_euclidean_distance"] = -torch.cdist(zc.double(), zc.double()).numpy()
        reps[f"tch_{g}_cosine"] = cosm(zc.numpy())
        rc, rw = zc.norm(dim=-1).numpy(), zw.norm(dim=-1).numpy()
        H1[g] = dict(spearman_radius_vs_scale=float(-spearmanr(np.r_[rc, rw], np.r_[np.zeros(len(rc)), np.ones(len(rw))]).correlation),
                     frac_clip_radius_gt_parent=float((rc > rw[par]).mean()), clip_radius=[float(rc.min()), float(rc.max())], window_radius=[float(rw.min()), float(rw.max())])
    print("H1", json.dumps(H1, indent=1))
    cov = dict(apparatus=test.apparatus.value_counts().to_dict(), n_sets=int(test["set"].nunique()), n_elements=int(test.element.nunique()), n_videos=int(test.video_id.nunique()))
    print("TEST B COVERAGE", cov)
    R, Q = full_report(reps, test, "test_B")
    sib = []
    for name in reps:
        if name == "duration_only_control": continue
        s_ = sibling_top1(reps[name], test)
        sib.append(dict(representation=name, queries=len(s_), correct=int(s_.correct.sum()), top1=s_.correct.mean(), chance=s_.chance.mean(),
                        video_macro=s_.groupby("video").correct.mean().mean()))
    sib = pd.DataFrame(sib)
    pairs = [paired(Q, "tch_hyperbolic_geodesic", "tch_euclidean_distance"), paired(Q, "tch_hyperbolic_geodesic", "frozen_vjepa2_cosine"),
             paired(Q, "tch_hyperbolic_geodesic", "pca32_cosine"), paired(Q, "tch_hyperbolic_geodesic", "step29A_hyperbolic_geodesic"),
             paired(Q, "tch_hyperbolic_geodesic", "tch_hyperbolic_cosine"), paired(Q, "tch_euclidean_distance", "pca32_cosine"),
             paired(Q, "frozen_vjepa2_cosine", "duration_only_control"), paired(Q, "step29A_hyperbolic_geodesic", "step29A_euclidean_cosine")]
    R.to_csv(f"{REP}/testB_hierarchy_metrics.csv", index=False); Q.to_csv(f"{REP}/testB_query_level.csv", index=False)
    sib.to_csv(f"{REP}/testB_sibling_top1.csv", index=False); ajson(f"{REP}/testB_paired_differences.json", pairs); ajson(f"{REP}/testB_H1.json", H1)
    print(R[["pool", "representation", "lift", "lift_ci95", "elem_top1", "set_top1", "app_top1"]].to_string())
    print(sib[["representation", "queries", "correct", "top1", "chance"]].to_string())
    print(json.dumps([{k: v for k, v in p_.items() if k != "per_video"} for p_ in pairs], indent=1))
    ajson(f"{REP}/step35_completion.json", dict(stage="35", run=RUN, status="COMPLETE", utc=now(), preflight=chk, coverage=cov, H1=H1,
          scored_once=True, tuning_on_test=False, models_frozen_sha256={g: c34["dev_validation_results"][f"{g}_checkpoint_sha256"] for g in ["hyperbolic", "euclidean"]}))
    print("STEP 35 COMPLETE")
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get("run") == RUN: os.remove(LOCK); print("lock released")
