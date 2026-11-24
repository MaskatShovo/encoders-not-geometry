# =====================================================================
# GATH-JEPA Step 32d - frozen V-JEPA 2 embeddings for the 835 locked test clips
# Agent: Claude Code. Coordinator: Maskat Ibne Wahid.  Requires a T4 GPU runtime.
# STAGE in {"gate", "embed", "validate"}.
#   gate     : preflight + lock + re-embed stored DEVELOPMENT frame tensors and compare
#              with stored development embeddings (must reproduce before any test batch)
#   embed    : resumable embedding of exactly the 835 Step 30H tensors (test-only folder)
#   validate : 835/1112 finite float32 (1024,), reports, handoff, release lock
# Embedding function copied verbatim from original notebook Step 26AF
# (extract_original_vjepa_embedding). NO retrieval scores / NO model evaluation here.
# =====================================================================
import os, json, glob, time, shutil, hashlib, datetime, platform
import numpy as np, pandas as pd, torch

STAGE = globals().get("STAGE", "gate"); SRC = globals().get("SRC", "")
AGENT = "Claude Code (claude-opus-5-5)"
NOTEBOOK = "https://colab.research.google.com/drive/1urBCkziItZ9PU_mTgxPXORBppGz2LmTD"
MOUNT = "/content/gdrive_verified"; ROOT = f"{MOUNT}/MyDrive/GATH_JEPA_personal"
if not os.path.isdir(ROOT):
    from google.colab import drive; drive.mount(MOUNT)
assert os.path.isdir(f"{ROOT}/features/finegym_vjepa2"), "Incomplete mount"
RES = f"{ROOT}/results"
D30G = f"{RES}/finegym_step30G_20261107T161150_889851Z"
D30H = f"{RES}/finegym_step32c_testB_frames"
TEST_FRAMES = f"{ROOT}/features/finegym_test_B_frames_step32c"
DEV_FRAMES = f"{ROOT}/features/finegym"; DEV_EMB = f"{ROOT}/features/finegym_vjepa2"
DEV_TS = f"{RES}/finegym_expanded_corrected_timestamps.csv"
OUT = f"{ROOT}/features/finegym_test_B_vjepa2_step32d"
WRITER_LOCK = f"{RES}/GATH_JEPA_ACTIVE_WRITER.lock"
MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()
def atext(p, t): open(p + ".tmp", "w").write(t); os.replace(p + ".tmp", p)
def ajson(p, o): atext(p, json.dumps(o, indent=2, default=str))

os.makedirs(OUT, exist_ok=True)
RI = f"{OUT}/run_info.json"
if os.path.exists(RI): RUN = json.load(open(RI))["run"]
else:
    RUN = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ajson(RI, dict(run=RUN, agent=AGENT, created_utc=now(), purpose="Step 32d frozen V-JEPA 2 Test B embeddings (sealed)"))
REP = f"{RES}/finegym_step32d_{RUN}"; os.makedirs(REP, exist_ok=True)
if SRC: atext(f"{REP}/step32d_code.py", SRC)
print(f"STAGE={STAGE} RUN={RUN}\nOUT={OUT}\nREP={REP}\n30H={D30H}")

comp30H = json.load(open(f"{D30H}/step32c_completion.json"))
assert comp30H["acceptance"]["PASS"], "Step 32c not complete"
man30H = pd.read_csv(f"{D30H}/test_B_tensor_manifest.csv").merge(pd.read_csv(f"{RES}/finegym_step32b_testB_plan/test_B_clip_plan.csv")[["element_id","parent_event_id"]], on="element_id")
assert len(man30H) == 1112 and man30H.element_id.is_unique
comp30G = json.load(open(f"{D30G}/step30G_completion.json"))
in30G = json.load(open(f"{D30G}/input_sha256.json"))

def preflight():
    c = {"plan_sha256_matches_30G": sha(f"{D30G}/test_clip_plan.csv") == comp30G["plan_sha256"],
         "query_sha256_matches_30G": sha(f"{D30G}/frozen_query_candidates.json") == comp30G["query_manifest_sha256"]}
    for p, h in in30G.items():
        hv = h if isinstance(h, str) else (h.get("sha256") if isinstance(h, dict) else None)
        c[f"protected_unchanged::{os.path.basename(p)}"] = sha(p, "sha256" if len(hv) == 64 else "md5") == hv
    return c

def acquire_lock():
    if os.path.exists(WRITER_LOCK):
        cur = json.load(open(WRITER_LOCK))
        if cur.get("agent") == AGENT and cur.get("run") == RUN and cur.get("stage") == "32d":
            print("Writer lock held by this run; resuming."); return
        raise SystemExit(f"STOP: writer lock held: {cur}")
    fd = os.open(WRITER_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(agent=AGENT, stage="32d", run=RUN, notebook=NOTEBOOK,
                                 acquired_utc=now(), status="ACTIVE"), indent=2).encode()); os.close(fd)
    print("Writer lock acquired")

_model = {}
def load_model():
    if _model: return _model["p"], _model["m"]
    from PIL import Image  # noqa
    import transformers
    from transformers import AutoModel, AutoVideoProcessor
    assert torch.cuda.is_available(), "T4 GPU is required"
    processor = AutoVideoProcessor.from_pretrained(MODEL_ID)
    m = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16, attn_implementation="sdpa").to("cuda")
    m.eval()
    for prm in m.parameters(): prm.requires_grad = False
    _model.update(p=processor, m=m, env=dict(torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0), python=platform.python_version(), model=MODEL_ID))
    print("ENV", _model["env"]); return processor, m

# ---- verbatim Step 26AF embedding function ----
def extract_original_vjepa_embedding(frame_path):
    from PIL import Image
    processor, vjepa_model = load_model()
    frames = torch.load(frame_path, map_location="cpu", weights_only=True)
    assert frames.shape == (16, 224, 224, 3)
    assert frames.dtype == torch.uint8
    video_frames = [Image.fromarray(frame.numpy()) for frame in frames]
    inputs = processor(videos=video_frames, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    with torch.inference_mode():
        outputs = vjepa_model(**inputs)
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze(0).float().cpu()
    assert embedding.shape == (1024,)
    assert torch.isfinite(embedding).all()
    return embedding

def valid_emb(p):
    try:
        e = torch.load(p, map_location="cpu", weights_only=True)
        return isinstance(e, torch.Tensor) and tuple(e.shape) == (1024,) and e.dtype == torch.float32 and bool(torch.isfinite(e).all())
    except Exception: return False

# =====================================================================
if STAGE == "gate":
    chk = preflight(); print(json.dumps(chk, indent=1))
    assert all(chk.values()), "Preflight failed"
    acquire_lock()
    dev = pd.read_csv(DEV_TS).sort_values("element_id")
    have = dev[[os.path.exists(f"{DEV_FRAMES}/{e}.pt") and os.path.exists(f"{DEV_EMB}/{e}.pt") for e in dev.element_id]]
    picks = []
    for vid, g in have.groupby("video_id"):            # one per development source video, deterministic middle row
        picks.append(g.iloc[len(g) // 2].element_id)
    rows = []
    for eid in picks:
        new = extract_original_vjepa_embedding(f"{DEV_FRAMES}/{eid}.pt")
        old = torch.load(f"{DEV_EMB}/{eid}.pt", map_location="cpu", weights_only=True).float()
        d = (new - old)
        rows.append(dict(element_id=eid, cosine=float(torch.nn.functional.cosine_similarity(new, old, dim=0)),
                         max_abs_diff=float(d.abs().max()), rmse=float(d.pow(2).mean().sqrt()),
                         exact_equal=bool(torch.equal(new, old))))
        print(rows[-1], flush=True)
    g = pd.DataFrame(rows); g.to_csv(f"{REP}/embedding_reproduction_gate.csv", index=False)
    ok = bool((g.cosine >= 0.9999).all())
    ajson(f"{REP}/gate.json", dict(stage="30I-gate", run=RUN, utc=now(), preflight=chk, env=_model["env"],
                                   criterion="cosine >= 0.9999 for every reproduced development embedding",
                                   all_exact=bool(g.exact_equal.all()), PASS=ok, clips=rows))
    print("GATE PASS" if ok else "GATE FAIL - do not embed test clips")

elif STAGE == "embed":
    gate = json.load(open(f"{REP}/gate.json")); assert gate["PASS"], "Gate not passed"
    acquire_lock()
    LOG = f"{REP}/embedding_log.jsonl"; t0 = time.time(); done = skip = 0; fails = []
    ids = sorted(man30H.element_id)
    for i, eid in enumerate(ids):
        dst = f"{OUT}/{eid}.pt"
        if valid_emb(dst): skip += 1; continue
        rec = dict(utc=now(), element_id=eid)
        try:
            src = f"{TEST_FRAMES}/{eid}.pt"
            exp = man30H.set_index("element_id").loc[eid, "tensor_sha256"]
            fr = torch.load(src, map_location="cpu", weights_only=True)
            assert hashlib.sha256(fr.numpy().tobytes()).hexdigest() == exp, "frame tensor hash mismatch vs 30H manifest"
            e = extract_original_vjepa_embedding(src)
            torch.save(e, dst + ".tmp"); os.replace(dst + ".tmp", dst); assert valid_emb(dst)
            rec.update(status="OK", norm=float(e.norm()), emb_sha256=hashlib.sha256(e.numpy().tobytes()).hexdigest()); done += 1
        except Exception as ex:
            rec.update(status="FAIL", error=repr(ex)); fails.append(rec)
        with open(LOG, "a") as f: f.write(json.dumps(rec) + "\n")
        if (done + len(fails)) % 100 == 0 and (done + len(fails)):
            print(f"  {i+1}/1112 new={done} skipped={skip} fails={len(fails)} {(time.time()-t0)/60:.1f}min", flush=True)
    print(f"EMBED FINISHED new={done} skipped_valid={skip} failures={len(fails)}")
    for f in fails: print("FAIL", f)

elif STAGE == "validate":
    chk = preflight()
    planned = set(man30H.element_id)
    names = {os.path.basename(p)[:-3] for p in glob.glob(f"{OUT}/*.pt")}
    log = pd.read_json(f"{REP}/embedding_log.jsonl", lines=True)
    last = log.sort_values("utc").groupby("element_id").tail(1).set_index("element_id")
    rows = []
    for eid in sorted(planned):
        p = f"{OUT}/{eid}.pt"; r = dict(element_id=eid, path=p, valid=valid_emb(p))
        if r["valid"]:
            e = torch.load(p, map_location="cpu", weights_only=True)
            s = hashlib.sha256(e.numpy().tobytes()).hexdigest()
            r.update(norm=float(e.norm()), emb_sha256=s,
                     log_sha_match=bool(eid in last.index and last.loc[eid, "emb_sha256"] == s))
        rows.append(r)
    m = pd.DataFrame(rows).merge(man30H[["element_id", "video_id", "parent_event_id"]], on="element_id")
    m["log_sha_match"] = m.get("log_sha_match", False); m["log_sha_match"] = m["log_sha_match"].fillna(False).astype(bool)
    m.to_csv(f"{REP}/test_embedding_manifest.csv", index=False)
    n_ok = int((m.valid & m.log_sha_match).sum())
    E = torch.stack([torch.load(p, map_location="cpu", weights_only=True) for p in m[m.valid].path])
    acc = dict(valid_embeddings=f"{n_ok}/1112", all_835_valid=n_ok == 1112, unique=m.element_id.is_unique,
               missing=sorted(planned - names), extra=sorted(names - planned - set()),
               unresolved_failures=int(((log.status == "FAIL") & ~log.element_id.isin(m[m.valid].element_id)).sum()),
               norm_min=float(E.norm(dim=1).min()), norm_max=float(E.norm(dim=1).max()),
               n_distinct_embeddings=int(len(set(m.emb_sha256.dropna()))),
               preflight=chk, preflight_all_true=all(chk.values()),
               per_video=m.groupby("video_id").valid.sum().astype(int).to_dict())
    acc["PASS"] = bool(acc["all_835_valid"] and acc["unique"] and not acc["missing"] and not acc["extra"]
                       and acc["unresolved_failures"] == 0 and acc["preflight_all_true"] and acc["n_distinct_embeddings"] == 1112)
    print(json.dumps(acc, indent=1, default=str))
    gate = json.load(open(f"{REP}/gate.json")); status = "COMPLETE" if acc["PASS"] else "INCOMPLETE"
    ajson(f"{REP}/step32d_completion.json", dict(stage="32d", run=RUN, agent=AGENT, status=status, completed_utc=now(),
          output_dir=OUT, report_dir=REP, notebook=NOTEBOOK, acceptance=acc, gate=gate,
          embedding_function="verbatim Step 26AF extract_original_vjepa_embedding",
          retrieval_scores_computed=False, model_training=False, test_labels_used=False))
    ajson(f"{REP}/artifact_manifest.json", [dict(path=p, bytes=os.path.getsize(p), sha256=sha(p))
          for p in sorted(glob.glob(f"{REP}/*")) if os.path.isfile(p) and not p.endswith("artifact_manifest.json")])
    gl = gate["clips"]
    hand = f"""# GATH-JEPA HANDOFF SNAPSHOT

Research lead/coordinator: Maskat Ibne Wahid. Working agent: {AGENT}.
Working title: GATH-JEPA: Self-Supervised Temporal Hierarchy Learning in Euclidean and Hyperbolic Video Representations.

## Latest verified milestone
Step 32d {status}. Run {RUN}. Previous: Step 30H COMPLETE ({os.path.basename(D30H)}).
Notebook: {NOTEBOOK}

## What completed
- Preflight: 30G plan/query hashes and protected inputs unchanged: {acc['preflight_all_true']}.
- Embedding gate (before any test inference): verbatim Step 26AF function re-embedded {len(gl)} stored development frame tensors (one per development source video). Min cosine vs stored embeddings = {min(c['cosine'] for c in gl):.7f}; max abs diff = {max(c['max_abs_diff'] for c in gl):.3e}; all bit-exact = {gate['all_exact']}. Env: {gate['env']}.
- Test embeddings: {acc['valid_embeddings']} finite float32 (1024,) embeddings, {acc['n_distinct_embeddings']} distinct; missing={len(acc['missing'])}; extra={len(acc['extra'])}; unresolved failures={acc['unresolved_failures']}. Each input frame tensor's sha256 was checked against the 30H manifest before embedding.
- Per video: {acc['per_video']}. L2 norm range {acc['norm_min']:.3f}-{acc['norm_max']:.3f}.
- NO retrieval scores, NO model evaluation, NO training, NO test labels used.

## Exact files
- Embeddings (test-only, NEW): {OUT}/<element_id>.pt (+ run_info.json)
- Completion: {REP}/step32d_completion.json
- Manifest: {REP}/test_embedding_manifest.csv ; Log: {REP}/embedding_log.jsonl
- Gate: {REP}/gate.json, {REP}/embedding_reproduction_gate.csv ; Code: {REP}/step32d_code.py
- Artifact hashes: {REP}/artifact_manifest.json

## Next task (recommended order, coordinator to confirm)
Phase 2 metric design on DEVELOPMENT data only (383 clips): define event / set / element hierarchy-aware metrics and controls
from FineGym annotations (document where set-level labels are or are not available), and freeze them in a predeclared
protocol file BEFORE scoring the test embeddings. Then Step 31: single locked test evaluation of frozen V-JEPA cosine,
saved train-only PCA-32, Step 29A Euclidean, Step 29A hyperbolic geodesic and hyperbolic-cosine ablation on the
frozen 270 queries plus the frozen Phase 2 metrics; per-video and video-macro reporting with source-video uncertainty.
No fitting/tuning on the six test videos.

Safe for another agent to take over: {'YES' if acc['PASS'] else 'ONLY after reading step32d_completion.json'}.
Preserve earlier contributions and attribution. One writer/executor at a time.
"""
    atext(f"{REP}/GATH_JEPA_HANDOFF_{status}.md", hand)
    latest = f"{RES}/GATH_JEPA_HANDOFF_LATEST.md"
    if os.path.exists(latest) and not os.path.exists(f"{REP}/previous_handoff.md"): shutil.copyfile(latest, f"{REP}/previous_handoff.md")
    atext(latest, hand)
    if acc["PASS"] and os.path.exists(WRITER_LOCK) and json.load(open(WRITER_LOCK)).get("run") == RUN:
        os.remove(WRITER_LOCK); print("Writer lock released.")
    print(f"STEP 30I {status}")
