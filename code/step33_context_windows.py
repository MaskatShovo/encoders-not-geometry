# Step 33 - label-free 32 s context windows (Plan v2, Amendment A1) for DEVELOPMENT and TEST B videos.
# STAGE in {"plan","extract","embed","validate"}. Verbatim Step 26AC sampler (frames) + verbatim Step 26AF embedding.
# Windows: length 32 s, stride 16 s, laid over each annotated parent-event span (time only; NO action/set labels).
# Each clip -> parent window = containing window whose center is nearest the clip center.
import os, json, glob, shutil, hashlib, datetime
import numpy as np, pandas as pd, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
OUT = f'{R}/finegym_step33_context_windows'; FR = f'{ROOT}/features/finegym_context32_frames_step33'; EM = f'{ROOT}/features/finegym_context32_vjepa2_step33'
WRITER = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'; WORK = '/content/work33'
for d in (OUT, FR, EM, WORK): os.makedirs(d, exist_ok=True)
WIN, STRIDE = 32.0, 16.0
STAGE = globals().get('STAGE', 'plan')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fsha(p, a='sha256'):
    h = hashlib.new(a)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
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
def valid_frames(p):
    try: t = torch.load(p, map_location='cpu', weights_only=True); return tuple(t.shape) == (16, 224, 224, 3) and t.dtype == torch.uint8
    except Exception: return False

def sources():
    dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv'); dev['subset'] = 'development'
    tb = pd.read_csv(f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv'); tb['subset'] = 'test_B'
    cols = ['element_id', 'video_id', 'parent_event_id', 'absolute_start', 'absolute_end', 'subset']
    clips = pd.concat([dev[cols], tb[cols]], ignore_index=True)
    ann = json.load(open(f'{ROOT}/data/finegym/finegym_annotation_info_v1.1.json'))
    lockB = pd.read_csv(f'{R}/finegym_step32a_test_set_B_lock.csv')
    vids = {}
    for v in clips[clips.subset == 'development'].video_id.unique(): vids[v] = (glob.glob(f'{ROOT}/data/finegym/videos/{v}.*')[0], None)
    for r in lockB.itertuples(): vids[r.video_id] = (f'{ROOT}/data/finegym/independent_test_videos_B/{r.file_name}', r.copy_md5)
    return clips, ann, vids

if STAGE == 'plan':
    clips, ann, vids = sources()
    wins, assign = [], []
    for (v, pe), g in clips.groupby(['video_id', 'parent_event_id']):
        ek = pe[len(v) + 1:]; es, ee = map(float, ann[v][ek]['timestamps'][0])
        starts = list(np.arange(es, max(es, ee - WIN) + 1e-9, STRIDE))
        if starts[-1] + WIN < ee: starts.append(ee - WIN)
        starts = [max(0.0, s) for s in starts]
        ids = []
        for s in starts:
            wid = f'{v}_W_{s:010.3f}'; ids.append((wid, s))
            wins.append(dict(window_id=wid, video_id=v, parent_event_id=pe, start=round(s, 3), end=round(s + WIN, 3), subset=g.subset.iloc[0]))
        for r in g.itertuples():
            c = 0.5 * (r.absolute_start + r.absolute_end)
            cont = [(abs(s + WIN / 2 - c), wid) for wid, s in ids if s <= r.absolute_start + 1e-6 and s + WIN >= r.absolute_end - 1e-6]
            pool = cont if cont else [(abs(s + WIN / 2 - c), wid) for wid, s in ids]
            assign.append(dict(element_id=r.element_id, window_id=min(pool)[1], fully_contained=bool(cont), subset=r.subset))
    W = pd.DataFrame(wins).drop_duplicates('window_id'); A = pd.DataFrame(assign)
    assert not os.path.exists(f'{OUT}/windows.csv'), 'window plan already frozen'
    W.to_csv(f'{OUT}/windows.csv', index=False); A.to_csv(f'{OUT}/clip_to_window.csv', index=False)
    info = dict(stage='33-plan', utc=now(), amendment='A1', window_s=WIN, stride_s=STRIDE, windows=W.groupby('subset').size().to_dict(),
                clips=A.groupby('subset').size().to_dict(), fully_contained_fraction=float(A.fully_contained.mean()),
                windows_sha256=fsha(f'{OUT}/windows.csv'), assignment_sha256=fsha(f'{OUT}/clip_to_window.csv'), labels_used=False)
    json.dump(info, open(f'{OUT}/plan.json', 'w'), indent=2); print(json.dumps(info, indent=1))

def do_video(v, path, md5, rows):
    todo = [r for r in rows if not valid_frames(f"{FR}/{r['window_id']}.pt")]
    if not todo: return v, 0, 0
    dst = f'{WORK}/{os.path.basename(path)}'
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(path)):
        shutil.copyfile(path, dst + '.part'); os.replace(dst + '.part', dst)
    if md5: assert fsha(dst, 'md5') == md5, f'md5 mismatch {v}'
    ok = fail = 0; log = f'{OUT}/frames_log_{v}.jsonl'
    for r in todo:
        rec = dict(utc=now(), window_id=r['window_id'])
        try:
            t = extract_16_frames(dst, r['start'], r['end']); p = f"{FR}/{r['window_id']}.pt"
            torch.save(t, p + '.tmp'); os.replace(p + '.tmp', p)
            rec.update(status='OK', sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest()); ok += 1
        except Exception as e:
            rec.update(status='FAIL', error=repr(e)); fail += 1
        with open(log, 'a') as f: f.write(json.dumps(rec) + '\n')
    os.remove(dst); return v, ok, fail

if STAGE == 'extract':
    if os.path.exists(WRITER):
        cur = json.load(open(WRITER)); assert cur.get('stage') == '33', f'STOP: lock held {cur}'
    else: json.dump(dict(agent='Claude Code', stage='33', acquired_utc=now()), open(WRITER, 'w'))
    clips, ann, vids = sources(); W = pd.read_csv(f'{OUT}/windows.csv')
    with ProcessPoolExecutor(max_workers=2) as ex:
        jobs = [ex.submit(do_video, v, vids[v][0], vids[v][1], g[['window_id', 'start', 'end']].to_dict('records')) for v, g in W.groupby('video_id')]
        for f in as_completed(jobs): v, ok, fail = f.result(); print(f'{v}: new={ok} fail={fail} {now()}', flush=True)
    print('EXTRACT FINISHED')

if STAGE == 'embed':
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
    # gate: stored dev clip embeddings reproduce exactly in this environment
    dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').sort_values('element_id')
    gate = [bool(torch.equal(emb(torch.load(f'{ROOT}/features/finegym/{e}.pt', weights_only=True)),
                             torch.load(f'{ROOT}/features/finegym_vjepa2/{e}.pt', weights_only=True).float())) for e in dev.element_id.iloc[[0, 100, 200]]]
    print('EMBED GATE exact:', gate); assert all(gate)
    W = pd.read_csv(f'{OUT}/windows.csv'); done = 0
    for wid in W.window_id:
        dst = f'{EM}/{wid}.pt'
        if os.path.exists(dst): continue
        e = emb(torch.load(f'{FR}/{wid}.pt', weights_only=True)); torch.save(e, dst + '.tmp'); os.replace(dst + '.tmp', dst); done += 1
        if done % 100 == 0: print('embedded', done, flush=True)
    print('EMBED FINISHED', done)

if STAGE == 'validate':
    W = pd.read_csv(f'{OUT}/windows.csv'); bad = []
    for wid in W.window_id:
        fp, ep = f'{FR}/{wid}.pt', f'{EM}/{wid}.pt'
        if not (valid_frames(fp) and os.path.exists(ep)): bad.append(wid); continue
        e = torch.load(ep, weights_only=True)
        if tuple(e.shape) != (1024,) or not torch.isfinite(e).all(): bad.append(wid)
    acc = dict(windows=len(W), valid=len(W) - len(bad), bad=bad[:20], PASS=not bad)
    json.dump(dict(stage='33', utc=now(), acceptance=acc), open(f'{OUT}/step33_completion.json', 'w'), indent=2)
    print(json.dumps(acc, indent=1))
    if acc['PASS'] and os.path.exists(WRITER) and json.load(open(WRITER)).get('stage') == '33': os.remove(WRITER); print('lock released')
    print('STEP 33', 'COMPLETE' if acc['PASS'] else 'INCOMPLETE')
