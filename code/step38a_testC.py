# Step 38a (Plan v3) - build and SEAL Test C *before* any Step 38 training.
# Selection: fixed seed, no model scores. Videos are read straight from the source by Drive file id (downloaded to the VM only,
# md5-verified, deleted after use). Nothing is copied into Drive except frames, embeddings and the plan.
# Frames: verbatim Step 26AC sampler. Embeddings: verbatim Step 26AF V-JEPA 2, after a bit-exact gate on stored dev clips.
import os, json, glob, hashlib, datetime, io
import numpy as np, pandas as pd, cv2, torch
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
OUT = f'{R}/finegym_step38a_testC'; FR = f'{ROOT}/features/finegym_test_C_frames_step38a'; EM = f'{ROOT}/features/finegym_test_C_vjepa2_step38a'
WORK = '/content/work38a'; SEED, NVID, MINQ = 20261113, 10, 20
for d in (OUT, FR, EM, WORK): os.makedirs(d, exist_ok=True)
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fsha(p, a='sha256'):
    h = hashlib.new(a)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
assert not glob.glob(f'{ROOT}/models/finegym_step38*'), 'Step 38 models already exist - Test C can no longer be sealed independently'
if os.path.exists(LOCK): cur = json.load(open(LOCK)); assert cur.get('stage') == '38a', f'STOP: lock held {cur}'
else: json.dump(dict(agent='Claude Code', stage='38a', acquired_utc=now()), open(LOCK, 'w'))
from google.colab import auth; auth.authenticate_user()
from googleapiclient.discovery import build; from googleapiclient.http import MediaIoBaseDownload
svc = build('drive', 'v3')

# ---------- 1. selection (frozen once) ----------
LOCKC = f'{OUT}/test_C_lock.csv'
if not os.path.exists(LOCKC):
    pool = pd.read_csv(sorted(glob.glob(f'{R}/finegym_step30B_candidate_pool_*.csv'))[-1])
    inv = pd.read_csv(sorted(glob.glob(f'{R}/finegym_step30E_source_inventory_*.csv'))[-1])
    used = set(pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').video_id) | set(pd.read_csv(f'{R}/finegym_step30F_test_set_lock.csv').video_id) \
         | set(pd.read_csv(f'{R}/finegym_step32a_test_set_B_lock.csv').video_id) | set(pd.read_csv(sorted(glob.glob(f'{R}/finegym_step30B_shortlist_*.csv'))[-1]).video_id)
    inv['video_id'] = inv.name.str.rsplit('.', n=1).str[0]; inv = inv[inv.mime_type.str.startswith('video')].drop_duplicates('video_id')
    elig = pool[(~pool.video_id.isin(used)) & (pool.potential_queries >= MINQ) & pool.video_id.isin(inv.video_id)].sort_values('video_id')
    pick = sorted(np.random.default_rng(SEED).choice(elig.video_id.values, NVID, replace=False))
    rows = []
    for v in pick:
        r = inv[inv.video_id == v].iloc[0]; meta = svc.files().get(fileId=r.file_id, fields='id,name,md5Checksum,size').execute()
        rows.append(dict(video_id=v, file_name=meta['name'], file_id=r.file_id, size_bytes=int(meta['size']), md5=meta['md5Checksum'],
                         potential_queries=int(elig[elig.video_id == v].potential_queries.iloc[0])))
    L = pd.DataFrame(rows); L.to_csv(LOCKC, index=False)
    json.dump(dict(stage='38a-select', utc=now(), seed=SEED, n_videos=NVID, min_potential_queries=MINQ, eligible_pool=len(elig),
                   excluded_used=len(used), lock_sha256=fsha(LOCKC), selection='uniform random among unused eligible videos; no model scores'),
              open(f'{OUT}/select.json', 'w'), indent=2)
L = pd.read_csv(LOCKC); print(L[['video_id', 'size_bytes', 'potential_queries']].to_string(), 'total GB', round(L.size_bytes.sum() / 1e9, 2), flush=True)

# ---------- 2. clip plan (policy 30G-v1, same as Test B) ----------
def download(r):
    dst = f'{WORK}/{r.file_name}'
    if not (os.path.exists(dst) and os.path.getsize(dst) == r.size_bytes):
        req = svc.files().get_media(fileId=r.file_id)
        with io.FileIO(dst + '.part', 'wb') as fh:
            dl = MediaIoBaseDownload(fh, req, chunksize=200 << 20); done = False
            while not done: _, done = dl.next_chunk()
        os.replace(dst + '.part', dst)
    assert fsha(dst, 'md5') == r.md5, f'md5 mismatch {r.video_id}'; return dst
PLAN = f'{OUT}/test_C_clip_plan.csv'
if not os.path.exists(PLAN):
    mapping = pd.read_csv(f'{R}/finegym_complete_hierarchy_mapping.csv'); ann = json.load(open(f'{ROOT}/data/finegym/finegym_annotation_info_v1.1.json'))
    C = set(L.video_id)
    g99 = mapping[mapping['split'].astype(str).str.contains('Gym99', case=False)].copy(); g99['video_id'] = g99.element_id.astype(str).str.split('_E_').str[0]
    src = g99[g99.video_id.isin(C)].drop_duplicates('element_id').sort_values(['video_id', 'parent_event_id', 'element_id'])
    ev = []
    for (v, p), g in src.groupby(['video_id', 'parent_event_id']):
        c = g.element_class.value_counts(); ok = len(c) >= 2 and c.max() >= 2
        ev.append(dict(video_id=v, parent_event_id=p, eligible=ok, potential_queries=int(c[c >= 2].sum()) if ok else 0))
    ev = pd.DataFrame(ev); plan = src.merge(ev[ev.eligible][['video_id', 'parent_event_id']], on=['video_id', 'parent_event_id'], validate='many_to_one')
    dur = {}
    for r in L.itertuples():
        p = download(r); cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        dur[r.video_id] = n / fps if fps > 0 else float('nan'); print('downloaded', r.video_id, round(dur[r.video_id]), 's', flush=True)
    rows = []
    for r in plan.itertuples():
        rest = r.element_id[len(r.video_id) + 1:]; ek = rest[:rest.index('_A_')]; sk = rest[rest.index('_A_') + 1:]
        E = ann[r.video_id][ek]; es, ee = map(float, E['timestamps'][0]); seg = E['segments'][sk]
        rs = min(float(t[0]) for t in seg['timestamps']); re_ = max(float(t[1]) for t in seg['timestamps']); a0, a1 = es + rs, es + re_
        err = '' if (0 <= rs < re_) else 'bad_relative'
        if a1 > ee + 0.1: err += ' beyond_event'
        if a1 > dur[r.video_id] + 0.1: err += ' beyond_video'
        rows.append(dict(element_id=r.element_id, video_id=r.video_id, parent_event_id=r.parent_event_id, element_class=int(r.element_class),
                         split=r.split, event_key=ek, segment_key=sk, event_start=es, event_end=ee, absolute_start=a0, absolute_end=a1,
                         duration_seconds=round(a1 - a0, 4), video_duration=dur[r.video_id], timestamp_valid=err == '', timestamp_error=err.strip()))
    P = pd.DataFrame(rows); P['query_eligible'] = P.groupby(['video_id', 'parent_event_id', 'element_class']).element_id.transform('size') >= 2
    P = P[P.timestamp_valid].sort_values(['video_id', 'absolute_start', 'element_id']).reset_index(drop=True)
    P.to_csv(PLAN, index=False); ev.to_csv(f'{OUT}/test_C_event_eligibility.csv', index=False)
    print('PLAN', len(P), 'clips,', int(P.query_eligible.sum()), 'eligible queries', flush=True)
P = pd.read_csv(PLAN)

# ---------- 3. frames + embeddings, one pass per video ----------
def extract_16_frames(video_path, start, end):   # verbatim Step 26AC
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {video_path}')
    frames = []; times = np.linspace(start, end, 18)[1:-1]
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            success, frame = cap.read()
            if not success: raise RuntimeError(f'Failed to decode at {t:.3f}s')
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
    finally:
        cap.release()
    tensor = torch.from_numpy(np.stack(frames).copy())
    assert tensor.shape == (16, 224, 224, 3) and tensor.dtype == torch.uint8
    return tensor
from PIL import Image
from transformers import AutoModel, AutoVideoProcessor
MODEL_ID = 'facebook/vjepa2-vitl-fpc64-256'
processor = AutoVideoProcessor.from_pretrained(MODEL_ID)
m = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
for p_ in m.parameters(): p_.requires_grad = False
def emb(frames):   # verbatim Step 26AF
    vf = [Image.fromarray(fr.numpy()) for fr in frames]
    inp = {k: v.to('cuda') for k, v in processor(videos=vf, return_tensors='pt').items() if isinstance(v, torch.Tensor)}
    with torch.inference_mode():
        e = m(**inp).last_hidden_state.mean(dim=1).squeeze(0).float().cpu()
    assert e.shape == (1024,) and torch.isfinite(e).all(); return e
dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').sort_values('element_id')
gate = [bool(torch.equal(emb(torch.load(f'{ROOT}/features/finegym/{e}.pt', weights_only=True)),
                         torch.load(f'{ROOT}/features/finegym_vjepa2/{e}.pt', weights_only=True).float())) for e in dev.element_id.iloc[[0, 100, 200]]]
print('EMBED GATE exact:', gate, flush=True); assert all(gate)
log = f'{OUT}/frames_embed_log.jsonl'
for r in L.itertuples():
    rows = P[P.video_id == r.video_id]; todo = [x for x in rows.itertuples() if not os.path.exists(f'{EM}/{x.element_id}.pt')]
    if not todo: continue
    path = download(r); ok = fail = 0
    for x in todo:
        rec = dict(utc=now(), element_id=x.element_id)
        try:
            t = extract_16_frames(path, x.absolute_start, x.absolute_end)
            fp = f'{FR}/{x.element_id}.pt'; torch.save(t, fp + '.tmp'); os.replace(fp + '.tmp', fp)
            e = emb(t); ep = f'{EM}/{x.element_id}.pt'; torch.save(e, ep + '.tmp'); os.replace(ep + '.tmp', ep)
            rec.update(status='OK', frames_sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest()); ok += 1
        except Exception as ex:
            rec.update(status='FAIL', error=repr(ex)); fail += 1
        with open(log, 'a') as f: f.write(json.dumps(rec) + '\n')
    os.remove(path); print(r.video_id, 'ok', ok, 'fail', fail, now(), flush=True)

# ---------- 4. validate + seal ----------
bad = [e for e in P.element_id if not (os.path.exists(f'{FR}/{e}.pt') and os.path.exists(f'{EM}/{e}.pt'))]
X = np.stack([torch.load(f'{EM}/{e}.pt', weights_only=True).float().numpy() for e in sorted(P.element_id)]) if not bad else None
if X is not None:
    os.makedirs(f'{ROOT}/features/cache_step36', exist_ok=True)
    np.save(f'{ROOT}/features/cache_step36/testC_vjepa2.npy', X); pd.DataFrame(dict(element_id=sorted(P.element_id))).to_csv(f'{ROOT}/features/cache_step36/testC_element_ids.csv', index=False)
acc = dict(clips=len(P), valid=len(P) - len(bad), bad=bad[:20], PASS=not bad, eligible_queries=int(P.query_eligible.sum()), videos=int(P.video_id.nunique()))
json.dump(dict(stage='38a', utc=now(), status='SEALED' if acc['PASS'] else 'INCOMPLETE', acceptance=acc, embed_gate=gate,
               lock_sha256=fsha(LOCKC), plan_sha256=fsha(PLAN), sealed_before_step38_training=True,
               rule='Test C is scored ONCE, only after Step 38 models are frozen.'), open(f'{OUT}/step38a_completion.json', 'w'), indent=2)
print(json.dumps(acc, indent=1))
if acc['PASS'] and os.path.exists(LOCK) and json.load(open(LOCK)).get('stage') == '38a': os.remove(LOCK); print('lock released')
print('STEP 38a', 'SEALED' if acc['PASS'] else 'INCOMPLETE (re-run to resume)')
