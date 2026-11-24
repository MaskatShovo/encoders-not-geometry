# Step 40 (pre-registered, GATH_JEPA_Step40_PREREGISTRATION.md): hierarchy probe across 8 frozen encoders on Tests A, B, C.
# STAGE='embed' (T4) with TAGS=[...] computes/caches embeddings; STAGE='eval' (CPU ok) scores everything that is cached.
import os, re, json, glob, shutil, datetime, numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
CACHE = f'{ROOT}/features/cache_step40'; os.makedirs(CACHE, exist_ok=True); LOCAL = '/content/frames40'
SPLITS = {'testA': (f'{R}/finegym_step30G_20261107T161150_889851Z/test_clip_plan.csv', f'{ROOT}/features/finegym_independent_test_frames_step30H'),
          'testB': (f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv', f'{ROOT}/features/finegym_test_B_frames_step32c'),
          'testC': (f'{R}/finegym_step38a_testC/test_C_clip_plan.csv', f'{ROOT}/features/finegym_test_C_frames_step38a')}
ENC = {'vjepa2_L': ('vjepa2', 'facebook/vjepa2-vitl-fpc64-256'), 'vjepa2_H': ('vjepa2', 'facebook/vjepa2-vith-fpc64-256'),
       'vjepa2_g': ('vjepa2', 'facebook/vjepa2-vitg-fpc64-256'), 'videomae_B': ('videomae', 'MCG-NJU/videomae-base'),
       'videomae_L': ('videomae', 'MCG-NJU/videomae-large'), 'videomae_B_k400': ('videomae', 'MCG-NJU/videomae-base-finetuned-kinetics'),
       'dinov2_L': ('dinov2', 'facebook/dinov2-large'), 'clip_L': ('clip', 'openai/clip-vit-large-patch14')}
REUSE = {('vjepa2_L', s): (f'{ROOT}/features/cache_step36/{s}_vjepa2.npy', f'{ROOT}/features/cache_step36/{s}_element_ids.csv') for s in SPLITS}
REUSE.update({('videomae_B', s): (f'{ROOT}/features/cache_step37/{s}_videomae.npy', f'{ROOT}/features/cache_step37/{s}_element_ids.csv') for s in ['testA', 'testB']})
def plan(s): return pd.read_csv(SPLITS[s][0]).sort_values('element_id').reset_index(drop=True)
def cpath(tag, s): return f'{CACHE}/{s}_{tag}.npy', f'{CACHE}/{s}_{tag}_element_ids.csv'
def cached(tag, s):
    ids = plan(s).element_id.tolist()
    for p, i in [cpath(tag, s), REUSE.get((tag, s), (None, None))]:
        if p and os.path.exists(p) and pd.read_csv(i).element_id.tolist() == ids: return np.load(p)
    return None

def embed_stage(TAGS):
    from transformers import AutoModel, AutoVideoProcessor, VideoMAEImageProcessor, VideoMAEModel, AutoImageProcessor, CLIPModel, CLIPProcessor
    from PIL import Image
    for s, (_, fdir) in SPLITS.items():   # one-time local copy of frame tensors (fast re-reads for every encoder)
        os.makedirs(f'{LOCAL}/{s}', exist_ok=True); ids = plan(s).element_id.tolist()
        todo = [e for e in ids if not os.path.exists(f'{LOCAL}/{s}/{e}.pt')]
        with ThreadPoolExecutor(16) as ex: list(ex.map(lambda e: shutil.copy(f'{fdir}/{e}.pt', f'{LOCAL}/{s}/{e}.pt'), todo))
        print('frames local', s, len(ids), flush=True)
    log = {}
    for tag in TAGS:
        fam, mid = ENC[tag]
        if all(cached(tag, s) is not None for s in SPLITS): print(tag, 'all cached'); continue
        try:
            if fam == 'vjepa2':
                proc = AutoVideoProcessor.from_pretrained(mid); m = AutoModel.from_pretrained(mid, dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
                def f(fr):
                    inp = {k: v.to('cuda') for k, v in proc(videos=[Image.fromarray(x.numpy()) for x in fr], return_tensors='pt').items() if isinstance(v, torch.Tensor)}
                    return m(**inp).last_hidden_state.mean(1).squeeze(0)
            elif fam == 'videomae':
                proc = VideoMAEImageProcessor.from_pretrained(mid); m = VideoMAEModel.from_pretrained(mid, dtype=torch.float16).to('cuda').eval()
                def f(fr): return m(pixel_values=proc(list(fr.numpy()), return_tensors='pt')['pixel_values'].to('cuda', torch.float16)).last_hidden_state.mean(1).squeeze(0)
            elif fam == 'dinov2':
                proc = AutoImageProcessor.from_pretrained(mid); m = AutoModel.from_pretrained(mid, dtype=torch.float16).to('cuda').eval()
                def f(fr): return m(pixel_values=proc(list(fr.numpy()), return_tensors='pt')['pixel_values'].to('cuda', torch.float16)).pooler_output.mean(0)
            else:
                proc = CLIPProcessor.from_pretrained(mid); m = CLIPModel.from_pretrained(mid, dtype=torch.float16).to('cuda').eval()
                def f(fr):
                    o = m.get_image_features(pixel_values=proc(images=list(fr.numpy()), return_tensors='pt')['pixel_values'].to('cuda', torch.float16))
                    return (o if torch.is_tensor(o) else o.pooler_output).mean(0)   # fix: newer transformers return an output object
            commit = getattr(m.config, '_commit_hash', None)
            ld = lambda s, e: torch.load(f'{LOCAL}/{s}/{e}.pt', map_location='cpu', weights_only=True)
            with torch.inference_mode():
                g0 = plan('testA').element_id[0]; a = f(ld('testA', g0)).float().cpu(); b = f(ld('testA', g0)).float().cpu()
            gate = float((a - b).abs().max()); assert gate < 1e-3, f'gate {gate}'; dim = int(a.numel())
            for s in SPLITS:
                if cached(tag, s) is not None: continue
                ids = plan(s).element_id.tolist(); out = []
                with torch.inference_mode(), ThreadPoolExecutor(4) as ex:
                    for i, fr in enumerate(ex.map(lambda e: ld(s, e), ids)):
                        assert tuple(fr.shape) == (16, 224, 224, 3); out.append(f(fr).float().cpu().numpy())
                        if i % 300 == 0: print(tag, s, i, '/', len(ids), datetime.datetime.now().strftime('%H:%M:%S'), flush=True)
                X = np.stack(out); assert np.isfinite(X).all(); p, ci = cpath(tag, s); np.save(p, X); pd.DataFrame(dict(element_id=ids)).to_csv(ci, index=False)
            log[tag] = dict(model=mid, commit=commit, gate=gate, dim=dim, status='ok')
        except Exception as ex_:
            log[tag] = dict(model=mid, status='FAILED', error=repr(ex_)[:300]); print('FAILED', tag, repr(ex_)[:300], flush=True)
        finally:
            for v in ['m', 'proc']: globals().pop(v, None)
            torch.cuda.empty_cache()
        print(tag, log[tag], flush=True)
    p = f'{CACHE}/embed_log.json'; old = json.load(open(p)) if os.path.exists(p) else {}; old.update(log); json.dump(old, open(p, 'w'), indent=2)

def eval_stage():
    RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_step40_encoder_benchmark_{RUN}'; os.makedirs(OUT)
    rows = [re.match(r'Clabel:\s*(\d+); set:\s*(\d+);', l).groups() for l in open(f'{ROOT}/data/finegym/categories/gym99_categories.txt') if l.strip()]
    E2S = {int(c): int(s) for c, s in rows}; rng = np.random.default_rng(0)
    def cosm(X): X = np.asarray(X, np.float64); X = X / np.linalg.norm(X, axis=1, keepdims=True); return X @ X.T
    def lifts(Sim, df, tol):
        vid = df.video_id.values; d = df.duration_seconds.values.astype(float); E, S, A = df.element.values, df['set'].values, df.app.values
        L = np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 1, 0))); out = []
        for i in range(len(df)):
            msk = vid != vid[i]
            if tol: msk &= np.abs(np.log(d / d[i])) <= np.log(1 + tol)
            c = np.where(msk)[0]
            if len(c): j = c[np.argmax(Sim[i, c])]; out.append((i, vid[i], (L[i, j] - L[i, c].mean()) / 3))
        return pd.DataFrame(out, columns=['q', 'video', 'lift']).set_index('q')
    def sboot(parts):   # parts: list of (videos, values) per test set; stratified video bootstrap of the pooled mean
        ms = []
        for _ in range(2000):
            vals = []
            for v, x in parts:
                u = np.unique(v); g = {k: x[v == k] for k in u}; vals += [g[k] for k in rng.choice(u, len(u))]
            ms.append(np.concatenate(vals).mean())
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    D = {}
    for s in SPLITS:
        df = plan(s)
        if 'duration_seconds' not in df: df['duration_seconds'] = df.absolute_end - df.absolute_start
        df['element'] = df.element_class.astype(int); df['set'] = df.element.map(E2S); df['app'] = df['set'].map(lambda x: x if x < 10 else x // 10); D[s] = df
    tags = [t for t in ENC if all(cached(t, s) is not None for s in SPLITS)]; print('complete encoders:', tags)
    Q = {}
    for pool, tol in [('matched25', 0.25), ('unmatched', None)]:
        for s, df in D.items():
            dur = df.duration_seconds.values.astype(float); Q[(pool, s, 'duration_only')] = lifts(-np.abs(dur[:, None] - dur[None]), df, tol)
            for t in tags: Q[(pool, s, t)] = lifts(cosm(cached(t, s)), df, tol)
    summ, pairs = [], []
    for pool in ['matched25', 'unmatched']:
        for t in tags + ['duration_only']:
            parts = [(Q[(pool, s, t)].video.values, Q[(pool, s, t)].lift.values) for s in SPLITS]
            row = dict(pool=pool, encoder=t, pooled=round(float(np.concatenate([p[1] for p in parts]).mean()), 4), ci95=sboot(parts))
            for s in SPLITS: row[s] = round(Q[(pool, s, t)].lift.mean(), 4)
            summ.append(row)
        comps = [(t, 'duration_only', 'H4') for t in tags if t in ['vjepa2_L', 'vjepa2_H', 'vjepa2_g', 'videomae_B', 'videomae_L']]
        comps += [('vjepa2_L', 'videomae_L', 'H5'), ('vjepa2_H', 'vjepa2_L', 'H6-descr'), ('vjepa2_g', 'vjepa2_H', 'H6-descr'),
                  ('vjepa2_L', 'dinov2_L', 'explor'), ('vjepa2_L', 'clip_L', 'explor'), ('videomae_B_k400', 'videomae_B', 'explor'), ('dinov2_L', 'clip_L', 'explor')]
        for a, b, role in comps:
            if a not in tags + ['duration_only'] or b not in tags + ['duration_only']: continue
            parts = []
            for s in SPLITS:
                x, y = Q[(pool, s, a)], Q[(pool, s, b)].loc[Q[(pool, s, a)].index]; parts.append((x.video.values, (x.lift - y.lift).values))
            pairs.append(dict(pool=pool, role=role if pool == 'matched25' else role + '(unmatched)', a=a, b=b,
                              diff=round(float(np.concatenate([p[1] for p in parts]).mean()), 4), ci95=sboot(parts)))
    S_, P_ = pd.DataFrame(summ), pd.DataFrame(pairs); S_.to_csv(f'{OUT}/step40_lift.csv', index=False); P_.to_csv(f'{OUT}/step40_pairs.csv', index=False)
    elog = json.load(open(f'{CACHE}/embed_log.json')) if os.path.exists(f'{CACHE}/embed_log.json') else {}
    json.dump(dict(stage='40', run=RUN, encoders=tags, missing=[t for t in ENC if t not in tags], embed_log=elog,
                   prereg='claude_workspace/GATH_JEPA_Step40_PREREGISTRATION.md'), open(f'{OUT}/step40_completion.json', 'w'), indent=2, default=str)
    pd.set_option('display.width', 220); print(S_.to_string()); print(P_.to_string()); print('STEP 40 EVAL DONE', OUT)

STAGE = globals().get('STAGE', 'embed')
assert not os.path.exists(LOCK) or json.load(open(LOCK)).get('stage') == '40', 'writer lock held: ' + open(LOCK).read()
json.dump(dict(agent='Claude Code', stage='40', utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), open(LOCK, 'w'))
try:
    embed_stage(globals().get('TAGS', list(ENC))) if STAGE == 'embed' else eval_stage()
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get('stage') == '40': os.remove(LOCK); print('lock released')
