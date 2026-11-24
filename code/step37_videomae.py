# Step 37 (Plan v3) - second frozen self-supervised encoder: VideoMAE-Base (self-supervised pretraining only, no labels).
# Runs on the SAME stored 16x224x224 uint8 frame tensors as V-JEPA 2. Pooling: mean of last_hidden_state (as V-JEPA).
# PCA-32 is fitted on development-TRAIN clips only. Evaluation: frozen protocol cross-video lift, plus the Step 36 duration-matched lift (+-25%).
import os, re, json, glob, datetime
import numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
CACHE = f'{ROOT}/features/cache_step37'; os.makedirs(CACHE, exist_ok=True); C36 = f'{ROOT}/features/cache_step36'
RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_step37_videomae_{RUN}'
MODEL_ID = 'MCG-NJU/videomae-base'   # self-supervised pretraining checkpoint (not the Kinetics-finetuned one)
SEED, NB, NN_ = 0, 2000, 200
assert not os.path.exists(LOCK), 'STOP: writer lock held: ' + open(LOCK).read()
json.dump(dict(agent='Claude Code', stage='37', run=RUN), open(LOCK, 'w')); os.makedirs(OUT)
try:
    from transformers import VideoMAEImageProcessor, VideoMAEModel
    proc = VideoMAEImageProcessor.from_pretrained(MODEL_ID)
    model = VideoMAEModel.from_pretrained(MODEL_ID).to('cuda').eval()
    commit = getattr(model.config, '_commit_hash', None); print('model', MODEL_ID, 'commit', commit, flush=True)
    def embed_batch(frames_list):
        inp = proc([list(f.numpy()) for f in frames_list], return_tensors='pt')
        with torch.inference_mode(): h = model(pixel_values=inp['pixel_values'].to('cuda')).last_hidden_state.mean(1)
        return h.float().cpu().numpy()
    def embed_split(name, ids, frame_dir):
        cp, ci = f'{CACHE}/{name}_videomae.npy', f'{CACHE}/{name}_element_ids.csv'
        if os.path.exists(cp) and pd.read_csv(ci).element_id.tolist() == list(ids): print(name, 'cached'); return np.load(cp)
        ld = lambda e: torch.load(f'{frame_dir}/{e}.pt', map_location='cpu', weights_only=True)
        out = []; B = 16
        with ThreadPoolExecutor(16) as ex:
            for s in range(0, len(ids), B):
                fr = list(ex.map(ld, ids[s:s + B])); assert all(tuple(f.shape) == (16, 224, 224, 3) for f in fr)
                out.append(embed_batch(fr))
                if (s // B) % 10 == 0: print(name, s + len(fr), '/', len(ids), datetime.datetime.now().strftime('%H:%M:%S'), flush=True)
        X = np.concatenate(out); assert X.shape == (len(ids), 768) and np.isfinite(X).all()
        np.save(cp, X); pd.DataFrame(dict(element_id=list(ids))).to_csv(ci, index=False); return X
    # determinism gate: same clip twice -> identical embedding
    dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv').sort_values('element_id').reset_index(drop=True)
    f0 = torch.load(f'{ROOT}/features/finegym/{dev.element_id[0]}.pt', weights_only=True)
    g = embed_batch([f0]); g2 = embed_batch([f0]); gate = float(np.abs(g - g2).max()); print('gate max diff', gate); assert gate < 1e-4
    Xdev = embed_split('dev', dev.element_id.tolist(), f'{ROOT}/features/finegym')
    tr = dev.pilot_split.astype(str).str.lower().eq('train').values
    pca = PCA(32, random_state=SEED).fit(normalize(Xdev[tr]))
    rows = [re.match(r'Clabel:\s*(\d+); set:\s*(\d+);', l).groups() for l in open(f'{ROOT}/data/finegym/categories/gym99_categories.txt') if l.strip()]
    E2S = {int(c): int(s) for c, s in rows}
    def cosm(Z): Z = np.asarray(Z, np.float64); Z = Z / np.linalg.norm(Z, axis=1, keepdims=True); return Z @ Z.T
    rng = np.random.default_rng(SEED)
    def boot(v, x):
        u = np.unique(v); gg = {k: x[v == k] for k in u}
        ms = [np.concatenate([gg[k] for k in rng.choice(u, len(u))]).mean() for _ in range(NB)]
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    def lifts(Sim, df, tol=None):
        vid = df.video_id.values; d = df.duration_seconds.values.astype(float); E, S, A = df.element.values, df['set'].values, df.app.values
        L = np.where(E[:, None] == E[None], 3, np.where(S[:, None] == S[None], 2, np.where(A[:, None] == A[None], 1, 0))); out = []
        for i in range(len(df)):
            m = vid != vid[i]
            if tol: m &= np.abs(np.log(d / d[i])) <= np.log(1 + tol)
            c = np.where(m)[0]
            if len(c): j = c[np.argmax(Sim[i, c])]; out.append((i, vid[i], (L[i, j] - L[i, c].mean()) / 3))
        return pd.DataFrame(out, columns=['q', 'video', 'lift'])
    summary, pairs = [], []
    for name, plan, fdir in [('testA', f'{R}/finegym_step30G_20261107T161150_889851Z/test_clip_plan.csv', f'{ROOT}/features/finegym_independent_test_frames_step30H'),
                             ('testB', f'{R}/finegym_step32b_testB_plan/test_B_clip_plan.csv', f'{ROOT}/features/finegym_test_B_frames_step32c')]:
        df = pd.read_csv(plan).sort_values('element_id').reset_index(drop=True)
        if 'duration_seconds' not in df: df['duration_seconds'] = df.absolute_end - df.absolute_start
        df['element'] = df.element_class.astype(int); df['set'] = df.element.map(E2S); df['app'] = df['set'].map(lambda s: s if s < 10 else s // 10)
        Xm = embed_split(name, df.element_id.tolist(), fdir)
        assert pd.read_csv(f'{C36}/{name}_element_ids.csv').element_id.tolist() == df.element_id.tolist(); Xv = np.load(f'{C36}/{name}_vjepa2.npy')
        dur = df.duration_seconds.values.astype(float)
        RP = {'videomae_frozen': cosm(normalize(Xm)), 'videomae_pca32': cosm(pca.transform(normalize(Xm))),
              'vjepa2_frozen': cosm(normalize(Xv)), 'duration_only': -np.abs(dur[:, None] - dur[None])}
        for tol in [None, 0.25]:
            Q = {k: lifts(s_, df, tol) for k, s_ in RP.items()}
            nulls = [lifts(cosm(np.random.default_rng(1000 + k).standard_normal((len(df), 64))), df, tol).lift.mean() for k in range(NN_)]
            for k, q in Q.items(): summary.append(dict(test=name, pool='unmatched' if tol is None else 'duration_matched_25', representation=k, n=len(q), lift=round(q.lift.mean(), 4), ci95=boot(q.video.values, q.lift.values)))
            summary.append(dict(test=name, pool='unmatched' if tol is None else 'duration_matched_25', representation='random_null', n=len(Q['vjepa2_frozen']), lift=round(float(np.mean(nulls)), 4), ci95=[round(float(np.percentile(nulls, 2.5)), 4), round(float(np.percentile(nulls, 97.5)), 4)]))
            for a, b in [('videomae_frozen', 'duration_only'), ('videomae_frozen', 'vjepa2_frozen'), ('videomae_pca32', 'videomae_frozen')]:
                x, y = Q[a].set_index('q'), Q[b].set_index('q'); dd = x.lift - y.lift
                pairs.append(dict(test=name, pool='unmatched' if tol is None else 'duration_matched_25', a=a, b=b, mean_diff=round(float(dd.mean()), 4), ci95=boot(x.video.values, dd.values)))
            print(name, tol, 'evaluated', flush=True)
    S_, P_ = pd.DataFrame(summary), pd.DataFrame(pairs)
    S_.to_csv(f'{OUT}/step37_lift.csv', index=False); P_.to_csv(f'{OUT}/step37_pairs.csv', index=False)
    json.dump(dict(stage='37', run=RUN, status='COMPLETE', model_id=MODEL_ID, hf_commit=commit, pooling='mean last_hidden_state', dims=768,
                   pca='32 comps, fit on dev-train only', gate_max_diff=gate, note='frozen encoder comparison; no training; tests A/B analysis labelled secondary'),
              open(f'{OUT}/step37_completion.json', 'w'), indent=2)
    pd.set_option('display.width', 200); print(S_.to_string()); print(P_.to_string()); print('STEP 37 COMPLETE', OUT)
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get('run') == RUN: os.remove(LOCK); print('lock released')
