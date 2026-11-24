# Step 32c - Test B frame tensors (sealed). Verbatim Step 26AC sampler; gate re-checks bit-exactness vs stored dev tensors.
# 2 worker processes (one video each). Atomic, resumable, per-clip JSONL log. No models, no labels used.
import os, json, glob, time, shutil, hashlib, datetime
import numpy as np, pandas as pd, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
PLAN = f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv'; PLAN_SHA = '0008581695678172c1b92942e6561123db4d881426e71c18fc10132cb35df980'
LOCKB = f'{R}/finegym_step32a_test_set_B_lock.csv'; VID = f'{ROOT}/data/finegym/independent_test_videos_B'
OUT = f'{ROOT}/features/finegym_test_B_frames_step32c'; REP = f'{R}/finegym_step32c_testB_frames'
WRITER = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'; WORK = '/content/work32c'
for d in (OUT, REP, WORK): os.makedirs(d, exist_ok=True)
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fsha(p, a='sha256'):
    h = hashlib.new(a)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def extract_16_frames(video_path, start, end, positions=None):   # verbatim Step 26AC (+ position logging)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {video_path}')
    frames = []; times = np.linspace(start, end, 18)[1:-1]
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
            success, frame = cap.read()
            if not success: raise RuntimeError(f'Failed to decode at {t:.3f}s')
            if positions is not None: positions.append((float(t), cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
    finally:
        cap.release()
    tensor = torch.from_numpy(np.stack(frames).copy())
    assert tensor.shape == (16, 224, 224, 3) and tensor.dtype == torch.uint8
    return tensor
def valid(p):
    try:
        t = torch.load(p, map_location='cpu', weights_only=True); return tuple(t.shape) == (16, 224, 224, 3) and t.dtype == torch.uint8
    except Exception: return False

def do_video(vid, file_name, md5, rows):
    log = f'{REP}/log_{vid}.jsonl'; todo = [r for r in rows if not valid(f"{OUT}/{r['element_id']}.pt")]
    if not todo: return vid, 0, 0
    dst = f'{WORK}/{file_name}'
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(f'{VID}/{file_name}')):
        shutil.copyfile(f'{VID}/{file_name}', dst + '.part'); os.replace(dst + '.part', dst)
    assert fsha(dst, 'md5') == md5, f'md5 mismatch {vid}'
    ok = fail = 0
    for r in todo:
        rec = dict(utc=now(), element_id=r['element_id'], video_id=vid); pos = []
        try:
            try: t = extract_16_frames(dst, r['absolute_start'], r['absolute_end'], pos)
            except RuntimeError as e:
                rec['first_attempt_error'] = str(e); pos = []; t = extract_16_frames(dst, r['absolute_start'], r['absolute_end'], pos)
            p = f"{OUT}/{r['element_id']}.pt"; torch.save(t, p + '.tmp'); os.replace(p + '.tmp', p)
            err = [abs(a - b) for a, b in pos]
            rec.update(status='OK', tensor_sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(), max_seek_error_s=max(err),
                       pixel_std=float(t.float().std())); ok += 1
        except Exception as e:
            rec.update(status='FAIL', error=repr(e)); fail += 1
        with open(log, 'a') as f: f.write(json.dumps(rec) + '\n')
    os.remove(dst); return vid, ok, fail

STAGE = globals().get('STAGE', 'extract')
assert fsha(PLAN) == PLAN_SHA, 'Test B plan changed!'
plan = pd.read_csv(PLAN); lock = pd.read_csv(LOCKB)
if STAGE == 'extract':
    if os.path.exists(WRITER):
        cur = json.load(open(WRITER)); assert cur.get('stage') == '32c', f'STOP: lock held {cur}'
    else:
        json.dump(dict(agent='Claude Code', stage='32c', acquired_utc=now()), open(WRITER, 'w'))
    # gate: verbatim sampler still bit-exact on stored DEVELOPMENT tensors in this Colab environment
    dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv')
    g = dev[dev.video_id == 'yj0pNXcTK0k'].sort_values('element_id').iloc[[0, 10, 20]]
    mp4 = glob.glob(f'{ROOT}/data/finegym/videos/yj0pNXcTK0k.*')[0]
    gate = [bool(torch.equal(extract_16_frames(mp4, float(r.absolute_start), float(r.absolute_end)),
                             torch.load(f'{ROOT}/features/finegym/{r.element_id}.pt', weights_only=True))) for r in g.itertuples()]
    print('GATE bit-exact:', gate, 'opencv', cv2.__version__); assert all(gate), 'GATE FAIL - sampler not reproducible in this env'
    json.dump(dict(gate=gate, opencv=cv2.__version__, utc=now()), open(f'{REP}/gate.json', 'w'))
    jobs = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for lr in lock.itertuples():
            rows = plan[plan.video_id == lr.video_id][['element_id', 'absolute_start', 'absolute_end']].to_dict('records')
            jobs.append(ex.submit(do_video, lr.video_id, lr.file_name, lr.copy_md5, rows))
        for f in as_completed(jobs):
            v, ok, fail = f.result(); print(f'{v}: new={ok} fail={fail}  {now()}', flush=True)
    print('EXTRACT FINISHED')
elif STAGE == 'validate':
    names = {os.path.basename(p)[:-3] for p in glob.glob(f'{OUT}/*.pt')}; planned = set(plan.element_id)
    logs = pd.concat([pd.read_json(p, lines=True) for p in glob.glob(f'{REP}/log_*.jsonl')])
    last = logs.sort_values('utc').groupby('element_id').tail(1).set_index('element_id')
    bad = []
    for e in sorted(planned):
        p = f'{OUT}/{e}.pt'
        if not valid(p): bad.append(e); continue
        t = torch.load(p, weights_only=True)
        if e not in last.index or last.loc[e, 'tensor_sha256'] != hashlib.sha256(t.numpy().tobytes()).hexdigest() or float(t.float().std()) <= 1.0: bad.append(e)
    man = last.loc[sorted(planned & set(last.index))].reset_index(); man.to_csv(f'{REP}/test_B_tensor_manifest.csv', index=False)
    acc = dict(valid=f'{len(planned) - len(bad)}/{len(planned)}', bad=bad[:20], missing=sorted(planned - names)[:20],
               extra=sorted(names - planned)[:20], max_seek_error_s=float(man.max_seek_error_s.max()),
               retries=int(logs.get('first_attempt_error', pd.Series(dtype=str)).notna().sum()))
    acc['PASS'] = not bad and not (planned - names) and not (names - planned)
    json.dump(dict(stage='32c', utc=now(), acceptance=acc, plan_sha256=PLAN_SHA, sealed=True), open(f'{REP}/step32c_completion.json', 'w'), indent=2)
    print(json.dumps(acc, indent=1))
    if acc['PASS'] and os.path.exists(WRITER) and json.load(open(WRITER)).get('stage') == '32c': os.remove(WRITER); print('lock released')
    print('STEP 32c', 'COMPLETE' if acc['PASS'] else 'INCOMPLETE')
