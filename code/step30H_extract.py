# =====================================================================
# GATH-JEPA Step 30H - independent-test frame-tensor extraction
# Agent: Claude Code. Coordinator: Maskat Ibne Wahid.
# Run via wrapper that sets STAGE in {"gate", "extract", "validate"} and SRC (this source).
#   gate     : preflight hashes + writer lock + reproduce stored DEVELOPMENT tensors bit-exactly
#   extract  : resumable extraction of exactly the 835 planned test clips (test-only folder)
#   validate : full validation, reports, handoff snapshot, release lock
# Sampler is copied verbatim from original notebook Step 26AC `extract_16_frames`.
# No models are loaded. No test labels are used. Nothing existing is modified.
# =====================================================================
import os, io, json, glob, time, shutil, hashlib, datetime, traceback
import numpy as np, pandas as pd, cv2, torch

STAGE = globals().get("STAGE", "gate")
SRC = globals().get("SRC", "")
AGENT = "Claude Code (claude-opus-5-5)"
NOTEBOOK = "https://colab.research.google.com/drive/1urBCkziItZ9PU_mTgxPXORBppGz2LmTD"

MOUNT = "/content/gdrive_verified"
ROOT = f"{MOUNT}/MyDrive/GATH_JEPA"
if not os.path.isdir(ROOT):
    from google.colab import drive; drive.mount(MOUNT)
assert os.path.isdir(f"{ROOT}/results") and os.path.isdir(f"{ROOT}/features/finegym"), "Incomplete mount"
RES = f"{ROOT}/results"
D30G = f"{RES}/finegym_step30G_20261107T161150_889851Z"
LOCKCSV = f"{RES}/finegym_step30F_test_set_lock.csv"
TEST_VID_DIR = f"{ROOT}/data/finegym/independent_test_videos"
DEV_VID_DIR = f"{ROOT}/data/finegym/videos"
DEV_FRAMES = f"{ROOT}/features/finegym"
DEV_TS = f"{RES}/finegym_expanded_corrected_timestamps.csv"
OUT = f"{ROOT}/features/finegym_independent_test_frames_step30H"      # NEW test-only folder
WRITER_LOCK = f"{RES}/GATH_JEPA_ACTIVE_WRITER.lock"
WORK = "/content/work30H"                                              # Colab VM disk, not user PC
os.makedirs(WORK, exist_ok=True)

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha256_file(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()
def atomic_write_text(path, text):
    tmp = path + ".tmp"; open(tmp, "w").write(text); os.replace(tmp, path)
def atomic_json(path, obj): atomic_write_text(path, json.dumps(obj, indent=2, default=str))

# ---------- run identity (persisted so reruns resume the same run) ----------
os.makedirs(OUT, exist_ok=True)
RUNINFO = f"{OUT}/run_info.json"
if os.path.exists(RUNINFO):
    RUN = json.load(open(RUNINFO))["run"]
else:
    RUN = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    atomic_json(RUNINFO, dict(run=RUN, agent=AGENT, created_utc=now(), purpose="Step 30H test frames",
                              plan=f"{D30G}/test_clip_plan.csv"))
REP = f"{RES}/finegym_step30H_{RUN}"
os.makedirs(REP, exist_ok=True)
if SRC: atomic_write_text(f"{REP}/step30H_code.py", SRC)
print(f"STAGE={STAGE} RUN={RUN}\nOUT={OUT}\nREP={REP}")

# ---------- verbatim original sampler (Step 26AC) + position logging only ----------
def extract_16_frames(video_path, start, end, positions=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    frames = []
    times = np.linspace(start, end, 18)[1:-1]
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            success, frame = cap.read()
            if not success:
                raise RuntimeError(f"Failed to decode at {t:.3f}s")
            if positions is not None:
                positions.append((float(t), cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
    finally:
        cap.release()
    tensor = torch.from_numpy(np.stack(frames).copy())
    assert tensor.shape == (16, 224, 224, 3)
    assert tensor.dtype == torch.uint8
    return tensor

def valid_tensor(path):
    try:
        t = torch.load(path, map_location="cpu", weights_only=True)
        return isinstance(t, torch.Tensor) and tuple(t.shape) == (16, 224, 224, 3) and t.dtype == torch.uint8
    except Exception:
        return False

def tensor_sha(t): return hashlib.sha256(t.numpy().tobytes()).hexdigest()

# ---------- preflight: hashes of protected inputs ----------
comp30G = json.load(open(f"{D30G}/step30G_completion.json"))
in30G = json.load(open(f"{D30G}/input_sha256.json"))
def preflight():
    chk = {}
    chk["plan_sha256_matches_30G"] = sha256_file(f"{D30G}/test_clip_plan.csv") == comp30G["plan_sha256"]
    chk["query_sha256_matches_30G"] = sha256_file(f"{D30G}/frozen_query_candidates.json") == comp30G["query_manifest_sha256"]
    for p, h in in30G.items():
        hv = h if isinstance(h, str) else (h.get("sha256") if isinstance(h, dict) else None)
        algo = "sha256" if (hv and len(hv) == 64) else "md5"
        chk[f"protected_unchanged::{os.path.basename(p)}"] = (sha256_file(p, algo) == hv) if hv else f"UNREADABLE_RECORD:{h}"
    return chk

lockdf = pd.read_csv(LOCKCSV, dtype={"video_id": str, "source_md5": str})
plan = pd.read_csv(f"{D30G}/test_clip_plan.csv")
assert len(plan) == 835 and plan.element_id.is_unique, "Plan changed?"
assert set(plan.video_id) == set(lockdf.video_id), "Plan/lock video mismatch"

def acquire_lock():
    mine = dict(agent=AGENT, stage="30H", run=RUN, notebook=NOTEBOOK, acquired_utc=now(), status="ACTIVE")
    if os.path.exists(WRITER_LOCK):
        cur = json.load(open(WRITER_LOCK))
        if cur.get("agent") == AGENT and cur.get("run") == RUN:
            print("Writer lock already held by this run; resuming."); return
        raise SystemExit(f"STOP: lock held by someone else: {cur}")
    fd = os.open(WRITER_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(mine, indent=2).encode()); os.close(fd)
    print("Writer lock acquired:", WRITER_LOCK)

def local_copy(src_path, expected_md5=None):
    dst = f"{WORK}/{os.path.basename(src_path)}"
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src_path)):
        t0 = time.time(); shutil.copyfile(src_path, dst + ".part"); os.replace(dst + ".part", dst)
        print(f"  copied {os.path.basename(src_path)} to VM disk in {time.time()-t0:.0f}s", flush=True)
    if expected_md5:
        got = sha256_file(dst, "md5")
        assert got == expected_md5.lower(), f"MD5 mismatch on local copy {dst}: {got} vs {expected_md5}"
    return dst

# =====================================================================
if STAGE == "gate":
    chk = preflight(); print(json.dumps(chk, indent=1))
    assert all(v is True for v in chk.values()), "Preflight failed - STOP"
    acquire_lock()
    dev = pd.read_csv(DEV_TS)
    print("dev timestamp columns:", list(dev.columns))
    assert {"element_id", "video_id", "absolute_start", "absolute_end"} <= set(dev.columns)
    picks = []
    for vid, n in [("uDZVn-K4GE4", 3), ("yj0pNXcTK0k", 2)]:
        g = dev[dev.video_id == vid].sort_values("element_id")
        g = g[[os.path.exists(f"{DEV_FRAMES}/{e}.pt") for e in g.element_id]]
        idx = np.linspace(0, len(g) - 1, n).round().astype(int)
        picks += [g.iloc[i] for i in idx]
    rows = []
    for r in picks:
        vids = [p for p in glob.glob(f"{DEV_VID_DIR}/{r.video_id}.*")]
        assert len(vids) == 1, vids
        src_path = local_copy(vids[0]) if vids[0].endswith(".mkv") else vids[0]
        new = extract_16_frames(src_path, float(r.absolute_start), float(r.absolute_end))
        old = torch.load(f"{DEV_FRAMES}/{r.element_id}.pt", map_location="cpu", weights_only=True)
        diff = (new.int() - old.int()).abs()
        rows.append(dict(element_id=r.element_id, read_from=("vm_copy" if src_path.startswith(WORK) else "drive"),
                         exact_equal=bool(torch.equal(new, old)), max_abs_diff=int(diff.max()),
                         mean_abs_diff=float(diff.float().mean())))
        print(rows[-1], flush=True)
    g = pd.DataFrame(rows); g.to_csv(f"{REP}/reproduction_gate.csv", index=False)
    ok = bool(g.exact_equal.all())
    atomic_json(f"{REP}/gate.json", dict(stage="30H-gate", run=RUN, utc=now(), preflight=chk,
                                         reproduction_exact=ok, clips=rows))
    for f in glob.glob(f"{WORK}/*"): os.remove(f)
    print("GATE PASS (bit-exact reproduction of stored development tensors)" if ok else
          "GATE FAIL - do NOT extract; inspect reproduction_gate.csv")

# =====================================================================
elif STAGE == "extract":
    gate = json.load(open(f"{REP}/gate.json"))
    assert gate["reproduction_exact"], "Gate not passed"
    acquire_lock()
    LOG = f"{REP}/extraction_log.jsonl"
    order = plan.sort_values(["video_id", "absolute_start", "element_id"])
    t_all = time.time(); done = skipped = 0; failures = []
    for vid, g in order.groupby("video_id", sort=True):
        lr = lockdf[lockdf.video_id == vid].iloc[0]
        todo = [r for r in g.itertuples() if not valid_tensor(f"{OUT}/{r.element_id}.pt")]
        skipped += len(g) - len(todo)
        print(f"[{vid}] planned={len(g)} already_valid={len(g)-len(todo)} todo={len(todo)}", flush=True)
        if not todo: continue
        src_path = local_copy(f"{TEST_VID_DIR}/{lr.file_name}", lr.source_md5)
        for i, r in enumerate(todo):
            dst = f"{OUT}/{r.element_id}.pt"; pos = []; t0 = time.time()
            rec = dict(utc=now(), element_id=r.element_id, video_id=vid,
                       start=float(r.absolute_start), end=float(r.absolute_end))
            try:
                try:
                    t = extract_16_frames(src_path, float(r.absolute_start), float(r.absolute_end), pos)
                except RuntimeError as e:          # one identical retry with a fresh capture; logged
                    rec["first_attempt_error"] = str(e); pos = []
                    t = extract_16_frames(src_path, float(r.absolute_start), float(r.absolute_end), pos)
                tmp = dst + ".tmp"; torch.save(t, tmp); os.replace(tmp, dst)
                assert valid_tensor(dst)
                err = [abs(a - b) for a, b in pos]
                rec.update(status="OK", tensor_sha256=tensor_sha(t), max_seek_error_s=max(err),
                           mean_seek_error_s=float(np.mean(err)), pixel_std=float(t.float().std()),
                           seconds=round(time.time() - t0, 2))
                done += 1
            except Exception as e:
                rec.update(status="FAIL", error=repr(e)); failures.append(rec)
            with open(LOG, "a") as f: f.write(json.dumps(rec) + "\n")
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"  {vid}: {i+1}/{len(todo)}  total_new={done} fails={len(failures)}  "
                      f"elapsed={(time.time()-t_all)/60:.1f}min", flush=True)
        os.remove(src_path)
    print(f"EXTRACT FINISHED new={done} skipped_valid={skipped} failures={len(failures)}")
    for f in failures: print("FAIL", f)

# =====================================================================
elif STAGE == "validate":
    chk = preflight()
    files = sorted(glob.glob(f"{OUT}/*.pt"))
    names = {os.path.basename(p)[:-3] for p in files}
    planned = set(plan.element_id)
    log = pd.read_json(f"{REP}/extraction_log.jsonl", lines=True)
    last = log.sort_values("utc").groupby("element_id").tail(1).set_index("element_id")
    rows = []
    for eid in sorted(planned):
        p = f"{OUT}/{eid}.pt"
        row = dict(element_id=eid, path=p, exists=os.path.exists(p))
        if row["exists"]:
            t = torch.load(p, map_location="cpu", weights_only=True)
            row.update(valid=isinstance(t, torch.Tensor) and tuple(t.shape) == (16, 224, 224, 3) and t.dtype == torch.uint8,
                       file_bytes=os.path.getsize(p), tensor_sha256=tensor_sha(t),
                       pixel_std=float(t.float().std()), nonblank=bool(t.float().std() > 1.0),
                       log_sha_match=(last.loc[eid, "tensor_sha256"] == tensor_sha(t)) if eid in last.index else False,
                       max_seek_error_s=last.loc[eid, "max_seek_error_s"] if eid in last.index else None)
        rows.append(row)
    man = pd.DataFrame(rows)
    for c in ["valid", "nonblank", "log_sha_match"]:
        man[c] = man.get(c, pd.Series(False, index=man.index)).fillna(False).astype(bool)
    man = man.merge(plan[["element_id", "video_id", "parent_event_id", "absolute_start", "absolute_end"]], on="element_id")
    man.to_csv(f"{REP}/test_tensor_manifest.csv", index=False)
    n_ok = int((man.exists & man.valid & man.nonblank & man.log_sha_match).sum())
    unresolved = log[(log.status == "FAIL") & (~log.element_id.isin(man[man.valid == True].element_id))]
    acc = dict(
        valid_tensors=f"{n_ok}/835",
        all_835_valid=n_ok == 835,
        unique_ids=man.element_id.is_unique,
        extra_unplanned_files=sorted(names - planned),
        missing=sorted(planned - names),
        unresolved_decode_failures=len(unresolved),
        retried_after_first_failure=int(log.get("first_attempt_error", pd.Series(dtype=str)).notna().sum()),
        max_seek_error_s=float(man.max_seek_error_s.max()),
        preflight=chk, preflight_all_true=all(v is True for v in chk.values()),
        per_video=man.groupby("video_id").valid.sum().astype(int).to_dict())
    acc["PASS"] = bool(acc["all_835_valid"] and acc["unique_ids"] and not acc["extra_unplanned_files"]
                       and not acc["missing"] and acc["unresolved_decode_failures"] == 0 and acc["preflight_all_true"])
    print(json.dumps(acc, indent=1, default=str))
    # visual contact sheet: one clip per video, first/middle/last frame
    from PIL import Image, ImageDraw
    pick = man[man.valid == True].groupby("video_id").apply(lambda g: g.iloc[len(g) // 2]).reset_index(drop=True)
    sheet = Image.new("RGB", (3 * 224, len(pick) * 244), "white"); d = ImageDraw.Draw(sheet)
    for i, r in enumerate(pick.itertuples()):
        t = torch.load(r.path, map_location="cpu", weights_only=True).numpy()
        for j, k in enumerate([0, 8, 15]): sheet.paste(Image.fromarray(t[k]), (j * 224, i * 244 + 20))
        d.text((4, i * 244 + 4), f"{r.element_id}  frames 0/8/15", fill="black")
    sheet.save(f"{REP}/visual_contact_sheet.png")
    comp = dict(stage="30H", run=RUN, agent=AGENT, status="COMPLETE" if acc["PASS"] else "INCOMPLETE",
                completed_utc=now(), output_dir=OUT, report_dir=REP, notebook=NOTEBOOK,
                acceptance=acc, sampler="verbatim Step 26AC extract_16_frames",
                gate=json.load(open(f"{REP}/gate.json")),
                model_loading=False, model_evaluation=False, test_labels_used=False)
    atomic_json(f"{REP}/step30H_completion.json", comp)
    arts = [dict(path=p, bytes=os.path.getsize(p), sha256=sha256_file(p)) for p in sorted(glob.glob(f"{REP}/*"))
            if os.path.isfile(p) and not p.endswith("artifact_manifest.json")]
    atomic_json(f"{REP}/artifact_manifest.json", arts)
    status = "COMPLETE" if acc["PASS"] else "INCOMPLETE"
    hand = f"""# GATH-JEPA HANDOFF SNAPSHOT

Research lead/coordinator: Maskat Ibne Wahid. Working agent: {AGENT}.
Working title: GATH-JEPA: Self-Supervised Temporal Hierarchy Learning in Euclidean and Hyperbolic Video Representations.

## Latest verified milestone
Step 30H {status}. Run {RUN}. Previous: Step 30G COMPLETE (run 20261107T161150_889851Z, Codex).
Notebook: {NOTEBOOK}

## What completed
- Preflight: 30G plan sha256 and query-manifest sha256 match step30G_completion.json; protected inputs (input_sha256.json) unchanged: {acc['preflight_all_true']}.
- Reproduction gate: verbatim Step 26AC sampler re-extracted {len(json.load(open(f'{REP}/gate.json'))['clips'])} stored DEVELOPMENT tensors (mkv via VM copy, mp4 via Drive); bit-exact: {json.load(open(f'{REP}/gate.json'))['reproduction_exact']}.
- Test extraction: {acc['valid_tensors']} valid uint8 (16,224,224,3) tensors; missing={len(acc['missing'])}; unplanned extra files={len(acc['extra_unplanned_files'])}; unresolved decode failures={acc['unresolved_decode_failures']}; clips that needed one identical retry={acc['retried_after_first_failure']}; max seek error={acc['max_seek_error_s']:.4f}s.
- Per video: {acc['per_video']}
- Each video was copied to the Colab VM disk and its MD5 re-verified against the 30F lock before decoding; copies deleted after use. Nothing downloaded to the user's PC.
- No model loaded, trained, evaluated or modified. No test labels used. No test embeddings yet.

## Problems / uncertainty
- Visual check covers one clip per video (visual_contact_sheet.png), not every frame.
- Seek error is OpenCV-reported position after read; it is a sanity signal, not ground truth.

## Exact files
- Tensors (test-only, NEW): {OUT}/<element_id>.pt  (+ run_info.json)
- Completion: {REP}/step30H_completion.json
- Tensor manifest (path, tensor sha256, seek error, nonblank): {REP}/test_tensor_manifest.csv
- Per-clip log: {REP}/extraction_log.jsonl
- Gate: {REP}/gate.json, {REP}/reproduction_gate.csv
- Visual: {REP}/visual_contact_sheet.png
- Code: {REP}/step30H_code.py
- Artifact hashes: {REP}/artifact_manifest.json
- Writer lock: {WRITER_LOCK} (released on COMPLETE)

## Next task: Step 30I - frozen V-JEPA 2 test embeddings (separately logged)
1. Acquire writer lock. GPU (T4) runtime. Inspect original notebook embedding cell (Steps 26AD-26AG) and reuse it verbatim: AutoVideoProcessor + frozen AutoModel facebook/vjepa2-vitl-fpc64-256, FP16/SDPA, PIL RGB frames via videos=, mean over last_hidden_state dim 1, float32 CPU (1024,).
2. Gate: re-embed several stored development tensors from features/finegym and compare with features/finegym_vjepa2 (cosine ~1, report max abs diff) BEFORE any test batch.
3. Embed exactly the 835 tensors listed in test_tensor_manifest.csv into a NEW test-only folder; atomic, resumable, logged.
Acceptance: 835/835 finite (1024,) float32 embeddings; gate passed; inputs unchanged. Do NOT compute any retrieval score yet; Phase 2 metrics are to be frozen on development data first.

Safe for another agent to take over: {'YES' if acc['PASS'] else 'ONLY after reading step30H_completion.json failures'}.
Preserve earlier contributions and attribution. One writer/executor at a time.
"""
    atomic_write_text(f"{REP}/GATH_JEPA_HANDOFF_{status}.md", hand)
    latest = f"{RES}/GATH_JEPA_HANDOFF_LATEST.md"
    if os.path.exists(latest) and not os.path.exists(f"{REP}/previous_handoff.md"):
        shutil.copyfile(latest, f"{REP}/previous_handoff.md")
    atomic_write_text(latest, hand)
    if acc["PASS"] and os.path.exists(WRITER_LOCK):
        cur = json.load(open(WRITER_LOCK))
        if cur.get("run") == RUN:
            os.remove(WRITER_LOCK); print("Writer lock released.")
    print(f"STEP 30H {status}")
