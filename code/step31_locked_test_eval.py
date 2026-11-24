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
os.write(fd, json.dumps(dict(agent=AGENT, stage=f"31-{STAGE}", run=RUN, acquired_utc=now())).encode()); os.close(fd)
REP = f"{RES}/finegym_step31_{STAGE}_{RUN}"; os.makedirs(REP, exist_ok=True)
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

    # ================= GATE: development reproduction =================
    dev = build(pd.read_csv(DEV_TS))
    Xd = torch.stack([torch.load(f"{DEV_EMB}/{e}.pt", map_location="cpu", weights_only=True).float() for e in dev.element_id]).numpy()
    reps_d, radii_d = representations(Xd, dev.duration_seconds.values.astype(float))
    val = dev.pilot_split.astype(str).str.lower().eq("validation").values
    expected = {"frozen_vjepa2_cosine": 33, "pca32_cosine": 32, "step29A_euclidean_cosine": 32,
                "step29A_hyperbolic_geodesic": 31, "step29A_hyperbolic_cosine_ablation": 33}
    gate = {}
    for name, exp in expected.items():
        s = sibling_top1(reps_d[name], dev); sv = s[val[s.q.values]]
        gate[name] = dict(val_correct=int(sv.correct.sum()), val_queries=len(sv), expected=exp, match=int(sv.correct.sum()) == exp and len(sv) == 77)
    print(json.dumps(gate, indent=1)); GATE_OK = all(v["match"] for v in gate.values())
    print("hyperbolic radii (dev):", float(radii_d.min()), float(radii_d.max()))

    if STAGE == "gate":
        Rd, Qd = full_report(reps_d, dev, "development")
        Rd.to_csv(f"{REP}/dev_phase2_metrics_corrected_pca_and_29A.csv", index=False)
        print(Rd[["pool", "representation", "lift", "lift_ci95", "elem_top1", "set_top1", "app_top1"]].to_string())
        ajson(f"{REP}/gate.json", dict(run=RUN, preflight=chk, dev_reproduction=gate, PASS=GATE_OK,
              erratum="Phase 2 dev run applied PCA to un-normalized embeddings; Step 28F/29A normalize first. "
                      "Corrected dev numbers in dev_phase2_metrics_corrected_pca_and_29A.csv. Metric definitions unchanged.",
              test_data_read=False))
        print("GATE PASS" if GATE_OK else "GATE FAIL - do not run test stage")

    # ================= TEST: single locked evaluation =================
    elif STAGE == "test":
        prev = sorted(glob.glob(f"{RES}/finegym_step31_gate_*/gate.json"))
        assert prev and json.load(open(prev[-1]))["PASS"] and GATE_OK, "Gate not passed"
        done = glob.glob(f"{RES}/finegym_step31_test_*/step31_completion.json")
        assert not done, f"Locked test already scored once: {done}"
        plan = pd.read_csv(f"{D30G}/test_clip_plan.csv").sort_values("element_id")
        test = build(plan)
        Xt = torch.stack([torch.load(f"{TEST_EMB}/{e}.pt", map_location="cpu", weights_only=True).float() for e in test.element_id]).numpy()
        assert Xt.shape == (835, 1024)
        reps_t, radii_t = representations(Xt, test.duration_seconds.values.astype(float))
        cov = dict(apparatus=test.apparatus.value_counts().to_dict(), n_sets=int(test["set"].nunique()),
                   n_elements=int(test.element.nunique()), n_videos=int(test.video_id.nunique()))
        print("TEST COVERAGE", cov)
        R, Q = full_report(reps_t, test, "locked_test")
        sib = []
        for name in expected:
            s = sibling_top1(reps_t[name], test)
            sib.append(dict(representation=name, queries=len(s), correct=int(s.correct.sum()), top1=s.correct.mean(),
                            chance=s.chance.mean(), video_macro=s.groupby("video").correct.mean().mean(),
                            per_video=s.groupby("video").correct.mean().round(4).to_dict()))
        sib = pd.DataFrame(sib)
        pairs = [paired(Q, "step29A_hyperbolic_geodesic", "step29A_euclidean_cosine"),
                 paired(Q, "step29A_hyperbolic_geodesic", "step29A_hyperbolic_cosine_ablation"),
                 paired(Q, "frozen_vjepa2_cosine", "duration_only_control"),
                 paired(Q, "step29A_euclidean_cosine", "pca32_cosine"),
                 paired(Q, "frozen_vjepa2_cosine", "pca32_cosine")]
        R.to_csv(f"{REP}/test_hierarchy_metrics.csv", index=False); Q.to_csv(f"{REP}/test_query_level.csv", index=False)
        sib.to_csv(f"{REP}/test_sibling_top1_270.csv", index=False); ajson(f"{REP}/test_paired_differences.json", pairs)
        print(R[["pool", "representation", "lift", "lift_ci95", "elem_top1", "set_top1", "app_top1"]].to_string())
        print(sib[["representation", "queries", "correct", "top1", "chance", "video_macro"]].to_string())
        print(json.dumps(pairs, indent=1))
        ajson(f"{REP}/step31_completion.json", dict(stage="31", run=RUN, status="COMPLETE", utc=now(), preflight=chk,
              dev_gate=gate, coverage=cov, hyperbolic_radius_range=[float(radii_t.min()), float(radii_t.max())],
              scored_once=True, tuning_on_test=False, training=False))
        print("STEP 31 COMPLETE")
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get("run") == RUN: os.remove(LOCK); print("lock released")
