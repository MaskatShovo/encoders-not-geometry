# =====================================================================
# GATH-JEPA Phase 2 - hierarchy-aware metric design on DEVELOPMENT data only
# Agent: Claude Code. Coordinator: Maskat Ibne Wahid. CPU runtime is enough.
# - Fetches the official FineGym category files (gym99/set) to Drive; verifies sha256.
# - Builds apparatus -> set -> element labels for the 383 development clips.
# - Computes the candidate metrics + controls for frozen V-JEPA 2 and saved train-only PCA-32.
# - Freezes the protocol (definitions + hashes) for the single locked test evaluation (Step 31).
# Reads NOTHING from the locked test embeddings/frames. No training. No model selection on test.
# =====================================================================
import os, re, json, glob, hashlib, datetime, subprocess
import numpy as np, pandas as pd, torch

AGENT = "Claude Code (claude-opus-5-5)"
MOUNT = "/content/gdrive_verified"; ROOT = f"{MOUNT}/MyDrive/GATH_JEPA"
if not os.path.isdir(ROOT):
    from google.colab import drive; drive.mount(MOUNT)
RES = f"{ROOT}/results"; LOCK = f"{RES}/GATH_JEPA_ACTIVE_WRITER.lock"
DEV_TS = f"{RES}/finegym_expanded_corrected_timestamps.csv"
DEV_EMB = f"{ROOT}/features/finegym_vjepa2"
CAT_DIR = f"{ROOT}/data/finegym/categories"
CAT_URL = "https://sdolivia.github.io/FineGym/resources/dataset/"
CAT_SHA = {"gym99_categories.txt": "69b2537736c41e2a2bdd01390c686e6ad36e9d52ef5406328c5e4ef0c5e793f0",
           "set_categories.txt": "27e48dbecc34be1a06ef703ad3c8a10ea445649b3e90185f5f55569db0e3aacf",
           "gym288_categories.txt": "a1a3be890b8d46e947794902fb06bfbadd39a3ab9f18ac6a6091a8387594c6fb"}
SEED = 0; N_BOOT = 2000; N_NULL = 200
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()
def atext(p, t): open(p + ".tmp", "w").write(t); os.replace(p + ".tmp", p)
def ajson(p, o): atext(p, json.dumps(o, indent=2, default=str))

# ---------- lock ----------
RUN = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
if os.path.exists(LOCK): raise SystemExit(f"STOP: writer lock held: {open(LOCK).read()}")
fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
os.write(fd, json.dumps(dict(agent=AGENT, stage="Phase2-dev", run=RUN, acquired_utc=now(), status="ACTIVE")).encode()); os.close(fd)
REP = f"{RES}/finegym_phase2_dev_{RUN}"; os.makedirs(REP, exist_ok=True)
SRC = globals().get("SRC", "")
if SRC: atext(f"{REP}/phase2_dev_code.py", SRC)
print("RUN", RUN, "\nREP", REP)

try:
    # ---------- category files (official FineGym) ----------
    os.makedirs(CAT_DIR, exist_ok=True)
    for fn, h in CAT_SHA.items():
        p = f"{CAT_DIR}/{fn}"
        if not os.path.exists(p):
            subprocess.run(["wget", "-q", "-O", p + ".tmp", CAT_URL + fn], check=True); os.replace(p + ".tmp", p)
        assert sha(p) == h, f"category file hash mismatch: {fn}"
    print("category files OK:", CAT_DIR)
    rows = [re.match(r"Clabel:\s*(\d+); set:\s*(\d+); Glabel:\s*(\d+); (.*)", l).groups()
            for l in open(f"{CAT_DIR}/gym99_categories.txt", encoding="utf-8") if l.strip()]
    elem2set = {int(c): int(s) for c, s, g, n in rows}
    setname = {int(m.group(1)): m.group(2) for m in (re.match(r"set:\s*(\d+); (.*)", l) for l in open(f"{CAT_DIR}/set_categories.txt")) if m}
    APP = {1: "VT", 2: "FX", 3: "BB", 4: "UB"}
    def apparatus(s): return APP[s if s < 10 else s // 10]

    # ---------- development clips (383) ----------
    dev = pd.read_csv(DEV_TS)
    assert len(dev) == 383 and dev.element_id.is_unique, "unexpected dev table"
    dev["element"] = dev.element_class.astype(int)
    assert dev.element.between(0, 98).all(), "element_class is not Gym99 Clabel"
    dev["set"] = dev.element.map(elem2set); assert dev["set"].notna().all()
    dev["apparatus"] = dev["set"].map(apparatus)
    print("apparatus x event_class crosstab (consistency check):\n", pd.crosstab(dev.apparatus, dev.event_class))
    dev = dev.sort_values("element_id").reset_index(drop=True)
    X = torch.stack([torch.load(f"{DEV_EMB}/{e}.pt", map_location="cpu", weights_only=True).float() for e in dev.element_id]).numpy()
    assert X.shape == (383, 1024)

    # train-only PCA-32 (saved Step 28F parameters; never refit)
    pz = sorted(glob.glob(f"{RES}/finegym_step28F_pca_*.npz"))[-1]; P = np.load(pz)
    print("PCA npz:", os.path.basename(pz), list(P.keys()))
    Xp = (X - P["mean"]) @ P["components"].T
    assert Xp.shape[1] == 32

    # ---------- metric definitions ----------
    vid = dev.video_id.values; rout = dev.parent_event_id.values
    E = dev.element.values; S = dev["set"].values; A = dev.apparatus.values
    def level(i, j):  # 3 same element, 2 same set, 1 same apparatus, 0 otherwise
        return 3 if E[i] == E[j] else 2 if S[i] == S[j] else 1 if A[i] == A[j] else 0
    L = np.array([[level(i, j) for j in range(383)] for i in range(383)])
    def pool(i, mode):
        if mode == "cross_video": m = vid != vid[i]
        elif mode == "cross_routine_same_video": m = (vid == vid[i]) & (rout != rout[i])
        else: raise ValueError
        m = m.copy(); m[i] = False; return np.where(m)[0]
    def cos_sim(Z):
        Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Zn @ Zn.T
    def hns_queries(Sim, mode):
        out = []
        for i in range(383):
            c = pool(i, mode)
            if len(c) == 0: continue
            j = c[np.argmax(Sim[i, c])]
            out.append(dict(q=i, video=vid[i], split=dev.pilot_split[i], score=L[i, j], chance=L[i, c].mean(),
                            elem_hit=int(E[j] == E[i]), set_hit=int(S[j] == S[i]), app_hit=int(A[j] == A[i]),
                            has_same_elem=int((E[c] == E[i]).any())))
        return pd.DataFrame(out)
    def tree_spearman(Sim, mode):
        from scipy.stats import spearmanr
        r = []
        for i in range(383):
            c = pool(i, mode)
            if len(np.unique(L[i, c])) > 1: r.append(spearmanr(Sim[i, c], L[i, c]).correlation)
        return float(np.nanmean(r))
    def map_at(Sim, mode, lvl):
        aps = []
        for i in range(383):
            c = pool(i, mode); rel = (L[i, c] >= lvl).astype(int)
            if rel.sum() == 0: continue
            o = np.argsort(-Sim[i, c]); r = rel[o]; hits = np.cumsum(r)
            aps.append(float((hits / np.arange(1, len(r) + 1))[r == 1].mean()))
        return float(np.mean(aps))
    rng = np.random.default_rng(SEED)
    def boot_video_ci(df, col):
        vids = df.video.unique(); g = {v: df[df.video == v][col].values for v in vids}; ms = []
        for _ in range(N_BOOT):
            pick = rng.choice(vids, len(vids), replace=True); ms.append(np.concatenate([g[v] for v in pick]).mean())
        return [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]
    def summarize(name, Sim, mode):
        q = hns_queries(Sim, mode); q["hns"] = q.score / 3; q["lift"] = (q.score - q.chance) / 3
        pv = q.groupby("video")[["hns", "lift"]].mean()
        el = q[q.has_same_elem == 1]
        return q, dict(representation=name, pool=mode, n_queries=len(q), HNS=float(q.hns.mean()),
                       chance_HNS=float((q.chance / 3).mean()), lift=float(q.lift.mean()),
                       lift_ci95_video_bootstrap=boot_video_ci(q, "lift"),
                       video_macro_lift=float(pv.lift.mean()), per_video_lift=pv.lift.round(4).to_dict(),
                       element_top1=float(el.elem_hit.mean()), set_top1=float(q.set_hit.mean()),
                       apparatus_top1=float(q.app_hit.mean()),
                       tree_spearman=tree_spearman(Sim, mode),
                       mAP_element=map_at(Sim, mode, 3), mAP_set=map_at(Sim, mode, 2),
                       lift_train_videos=float(q[q.split.astype(str).str.contains("train", case=False)].lift.mean()),
                       lift_val_videos=float(q[~q.split.astype(str).str.contains("train", case=False)].lift.mean()))

    reps = {"frozen_vjepa2_cosine": cos_sim(X), "train_only_pca32_cosine": cos_sim(Xp)}
    dur = dev.duration_seconds.values.astype(float); reps["duration_only_control"] = -np.abs(dur[:, None] - dur[None, :])
    results, qtabs = [], []
    for mode in ["cross_video", "cross_routine_same_video"]:
        for name, Sim in reps.items():
            q, s = summarize(name, Sim, mode); results.append(s); q["representation"] = name; q["pool"] = mode; qtabs.append(q)
        nulls = []
        for k in range(N_NULL):
            qn = hns_queries(cos_sim(np.random.default_rng(1000 + k).standard_normal((383, 1024))), mode)
            nulls.append(float(((qn.score - qn.chance) / 3).mean()))
        results.append(dict(representation=f"random_gaussian_null_x{N_NULL}", pool=mode, lift=float(np.mean(nulls)),
                            lift_null_95pct=[float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))]))
    R = pd.DataFrame(results); R.to_csv(f"{REP}/phase2_dev_metric_summary.csv", index=False)
    pd.concat(qtabs).to_csv(f"{REP}/phase2_dev_query_level.csv", index=False)
    cov = dict(n_clips=383, n_videos=int(dev.video_id.nunique()), n_routines=int(dev.parent_event_id.nunique()),
               apparatus=dev.apparatus.value_counts().to_dict(), n_sets=int(dev["set"].nunique()),
               n_elements=int(dev.element.nunique()),
               sets=dev["set"].map(setname).value_counts().to_dict())
    print(json.dumps(cov, indent=1, default=str))
    show = ["representation", "pool", "n_queries", "HNS", "chance_HNS", "lift", "lift_ci95_video_bootstrap",
            "element_top1", "set_top1", "apparatus_top1", "tree_spearman", "mAP_element", "mAP_set", "lift_null_95pct"]
    print(R[[c for c in show if c in R]].to_string())

    # ---------- frozen protocol for Step 31 ----------
    protocol = dict(
        protocol="GATH-JEPA Phase 2 hierarchy protocol v1", frozen_utc=now(), frozen_by=AGENT, run=RUN,
        designed_on="development data only (383 clips, 6 dev videos); no test data read",
        hierarchy="apparatus (VT/FX/BB/UB) -> set (official FineGym set_categories) -> element (Gym99 Clabel)",
        category_files={k: dict(sha256=v, source=CAT_URL + k) for k, v in CAT_SHA.items()},
        primary_metric=dict(name="cross-video Hierarchical Nearest-neighbour Score lift (HNS lift)",
            definition="For each query clip, candidates = all clips from OTHER source videos. NN by cosine similarity "
                       "(Poincare geodesic for hyperbolic models, plus the cosine ablation). Score 3 same element, 2 same set, "
                       "1 same apparatus, 0 otherwise; HNS = score/3. Chance = mean level over the candidate pool. "
                       "Lift = HNS - chance. Report mean lift, video-macro lift, 95% video-bootstrap CI (B=2000, seed 0)."),
        secondary_metrics=["cross_routine_same_video HNS lift (confound contrast)",
                           "element/set/apparatus top-1 (element only for queries with a same-element candidate)",
                           "tree Spearman between similarity and hierarchy level", "mAP at element and set relevance",
                           "Step 30G frozen within-parent-event sibling top-1 (270 test queries) for continuity"],
        controls=["random Gaussian embeddings null (200 seeds)", "duration-only similarity", "per-video and video-macro reporting"],
        representations_for_step31=["frozen V-JEPA 2 cosine", "saved train-only PCA-32 cosine (Step 28F npz, never refit)",
                                    "Step 29A Euclidean cosine", "Step 29A hyperbolic Poincare geodesic", "Step 29A hyperbolic cosine ablation"],
        test_rules=["score the locked test set once with this protocol", "no fitting, tuning or model selection on the 6 test videos",
                    "test pools: cross-video among the 835 test clips only; never mix development and test clips"],
        pca_file=os.path.basename(pz), pca_sha256=sha(pz),
        code_sha256=hashlib.sha256(SRC.encode()).hexdigest() if SRC else None)
    ajson(f"{REP}/phase2_protocol_FROZEN.json", protocol)
    psha = sha(f"{REP}/phase2_protocol_FROZEN.json")
    ajson(f"{REP}/phase2_completion.json", dict(stage="Phase2-dev", run=RUN, status="COMPLETE", utc=now(),
          protocol_sha256=psha, coverage=cov, test_data_read=False))
    print("PROTOCOL FROZEN sha256", psha)
    hand = f"""# GATH-JEPA HANDOFF SNAPSHOT

Research lead/coordinator: Maskat Ibne Wahid. Working agent: {AGENT}.

## Latest verified milestone
Phase 2 development metric design COMPLETE (run {RUN}). Previous: Step 30I COMPLETE.
- Official FineGym category files saved to data/finegym/categories/ (sha256 verified).
- Hierarchy apparatus -> set -> element built for the 383 development clips; metrics computed for frozen V-JEPA 2, train-only PCA-32, duration-only and random-Gaussian controls (development only).
- Frozen protocol: {REP}/phase2_protocol_FROZEN.json (sha256 {psha}). Primary metric: cross-video HNS lift.
- Results: {REP}/phase2_dev_metric_summary.csv, phase2_dev_query_level.csv. No test data read.

## Next task: Step 31 - single locked test evaluation
Verify the protocol sha256, then score the 835 test embeddings (features/finegym_independent_test_vjepa2_step30I) once
with: frozen V-JEPA 2 cosine, saved PCA-32 (never refit), Step 29A Euclidean cosine, Step 29A hyperbolic geodesic and
hyperbolic cosine ablation (inspect the Step 29A notebook code for the exact PCAResidualGeometry architecture; load
checkpoints weights_only; no training). Metrics: frozen protocol + Step 30G 270 sibling queries. Report per video,
video-macro, video-bootstrap CI, null controls. No tuning on test videos. Negative results are acceptable.

Safe for another agent to take over: YES. One writer at a time. Preserve attribution.
"""
    atext(f"{REP}/GATH_JEPA_HANDOFF_COMPLETE.md", hand)
    latest = f"{RES}/GATH_JEPA_HANDOFF_LATEST.md"
    if os.path.exists(latest): open(f"{REP}/previous_handoff.md", "w").write(open(latest).read())
    atext(latest, hand)
    print("PHASE 2 DEV COMPLETE")
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get("run") == RUN: os.remove(LOCK); print("lock released")
