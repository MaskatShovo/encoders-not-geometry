# Step 41 (pre-registered, GATH_JEPA_Step41_PREREGISTRATION.md): 8-encoder hierarchy benchmark on the Diving48 V2 test split.
# STAGE='embed' (T4): download (official SVCL Nextcloud links) -> VM only, sample 16 frames/clip, embed with 8 encoders, cache to Drive.
# STAGE='eval': hierarchical cross-video lift (prefix tree takeoff > somersault > twist > position), duration control, video bootstrap.
import os, json, glob, hashlib, subprocess, datetime, numpy as np, pandas as pd, torch, cv2
from concurrent.futures import ThreadPoolExecutor
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'; LOCK = f'{R}/GATH_JEPA_ACTIVE_WRITER.lock'
CACHE = f'{ROOT}/features/cache_step41_diving48'; os.makedirs(CACHE, exist_ok=True); VM = '/content/d48'; os.makedirs(VM, exist_ok=True)
URLS = {'rgb': 'https://nextcloud.nrp-nautilus.io/s/eqKMRFHqNCrP77L/download', 'vocab': 'https://nextcloud.nrp-nautilus.io/s/oWjtCkbw9G4qdSy/download',
        'test_v2': 'https://nextcloud.nrp-nautilus.io/s/mfr5pfaSNp5Zx8X/download'}
ENC = {'vjepa2_L': ('vjepa2', 'facebook/vjepa2-vitl-fpc64-256'), 'vjepa2_H': ('vjepa2', 'facebook/vjepa2-vith-fpc64-256'),
       'vjepa2_g': ('vjepa2', 'facebook/vjepa2-vitg-fpc64-256'), 'videomae_B': ('videomae', 'MCG-NJU/videomae-base'),
       'videomae_L': ('videomae', 'MCG-NJU/videomae-large'), 'videomae_B_k400': ('videomae', 'MCG-NJU/videomae-base-finetuned-kinetics'),
       'dinov2_L': ('dinov2', 'facebook/dinov2-large'), 'clip_L': ('clip', 'openai/clip-vit-large-patch14')}
FG = {'vjepa2_L': 0.2032, 'vjepa2_H': 0.2153, 'vjepa2_g': 0.2565, 'videomae_B': 0.1534, 'videomae_L': 0.1616, 'videomae_B_k400': 0.3480,
      'dinov2_L': 0.2770, 'clip_L': 0.1381}   # FineGym pooled duration-matched lifts (Step 40 final run) for the ranking comparison
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
def fetch(k, name):
    p = f'{VM}/{name}'
    if not os.path.exists(p): subprocess.run(['wget', '-q', '-O', p, URLS[k]], check=True)
    return p
def load_meta():
    voc = json.load(open(fetch('vocab', 'Diving48_vocab.json'))); te = json.load(open(fetch('test_v2', 'Diving48_V2_test.json')))
    df = pd.DataFrame(te); df['source'] = df.vid_name.str.rsplit('_', n=1).str[0]
    att = np.array([voc[int(l)] for l in df.label]); assert att.shape[1] == 4, att.shape   # (takeoff, somersault, twist, position)
    for i, c in enumerate(['takeoff', 'som', 'twist', 'pos']): df[c] = att[:, i]
    return df.sort_values('vid_name').reset_index(drop=True), voc

def embed_stage(TAGS):
    from transformers import AutoModel, AutoVideoProcessor, VideoMAEImageProcessor, VideoMAEModel, AutoImageProcessor, CLIPModel, CLIPProcessor
    from PIL import Image
    df, _ = load_meta()
    tar = fetch('rgb', 'Diving48_rgb.tar.gz'); print('rgb tar', os.path.getsize(tar) / 1e9, 'GB', flush=True)
    vids = f'{VM}/videos'
    if not os.path.isdir(vids) or len(glob.glob(f'{vids}/*.mp4')) < len(df):
        os.makedirs(vids, exist_ok=True)
        names = subprocess.run(f'tar -tzf {tar} | head -3', shell=True, capture_output=True, text=True).stdout.split(); print('tar sample', names, flush=True)
        prefix = names[0].rsplit('/', 1)[0] + '/' if '/' in names[0] else ''
        open(f'{VM}/want.txt', 'w').write('\n'.join(f'{prefix}{v}.mp4' for v in df.vid_name))
        subprocess.run(f'tar -xzf {tar} -C {VM} -T {VM}/want.txt', shell=True, check=False)
        for p in glob.glob(f'{VM}/**/*.mp4', recursive=True):
            if os.path.dirname(p) != vids: os.replace(p, f'{vids}/{os.path.basename(p)}')
    FR = f'{VM}/frames'; os.makedirs(FR, exist_ok=True); meta = []
    def frames(v):
        out = f'{FR}/{v}.npy'; cap = cv2.VideoCapture(f'{vids}/{v}.mp4'); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not os.path.exists(out):
            idx = np.linspace(0, max(n - 1, 0), 18)[1:-1].round().astype(int); fr = []
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, im = cap.read()
                if not ok: fr.append(fr[-1] if fr else np.zeros((224, 224, 3), np.uint8)); continue
                fr.append(np.ascontiguousarray(cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)[..., ::-1]))
            np.save(out, np.stack(fr).astype(np.uint8))
        cap.release(); return v, n, fps
    if os.path.exists(f'{CACHE}/test_meta.csv') and len(glob.glob(f'{FR}/*.npy')) >= len(df): meta = pd.read_csv(f'{CACHE}/test_meta.csv').values.tolist()
    else:
        with ThreadPoolExecutor(8) as ex: meta = list(ex.map(frames, df.vid_name))
    md = pd.DataFrame(meta, columns=['vid_name', 'n_frames', 'fps']); md.to_csv(f'{CACHE}/test_meta.csv', index=False)
    print('frames ready', len(md), 'missing videos', int((md.n_frames == 0).sum()), flush=True)
    ids = df.vid_name.tolist(); ld = lambda v: torch.from_numpy(np.load(f'{FR}/{v}.npy'))
    log = {}
    for tag in TAGS:
        fam, mid = ENC[tag]; cp = f'{CACHE}/test_{tag}.npy'
        if os.path.exists(cp): print(tag, 'cached'); continue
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
                    return (o if torch.is_tensor(o) else o.pooler_output).mean(0)
            with torch.inference_mode():
                a = f(ld(ids[0])).float().cpu(); b = f(ld(ids[0])).float().cpu(); gate = float((a - b).abs().max()); assert gate < 1e-3
                out = []
                with ThreadPoolExecutor(4) as ex:   # bounded prefetch (64 clips) to avoid RAM exhaustion
                    for s0 in range(0, len(ids), 64):
                        for j, fr in enumerate(ex.map(ld, ids[s0:s0 + 64])):
                            out.append(f(fr).float().cpu().numpy())
                        if s0 % 512 == 0: print(tag, s0, '/', len(ids), datetime.datetime.now().strftime('%H:%M:%S'), flush=True)
            X = np.stack(out); assert np.isfinite(X).all(); np.save(cp, X)
            log[tag] = dict(model=mid, commit=getattr(m.config, '_commit_hash', None), gate=gate, dim=int(X.shape[1]), status='ok')
        except Exception as e:
            log[tag] = dict(model=mid, status='FAILED', error=repr(e)[:300])
        finally:
            torch.cuda.empty_cache()
        print(tag, log[tag], flush=True)
    pd.DataFrame(dict(vid_name=ids)).to_csv(f'{CACHE}/test_ids.csv', index=False)
    p = f'{CACHE}/embed_log.json'; old = json.load(open(p)) if os.path.exists(p) else {}; old.update(log)
    old['_download'] = dict(rgb_sha256=sha(tar), rgb_bytes=os.path.getsize(tar), vocab_sha256=sha(f'{VM}/Diving48_vocab.json'), test_sha256=sha(f'{VM}/Diving48_V2_test.json'))
    json.dump(old, open(p, 'w'), indent=2)

def eval_stage():
    RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_step41_diving48_{RUN}'; os.makedirs(OUT)
    df, _ = load_meta(); md = pd.read_csv(f'{CACHE}/test_meta.csv').set_index('vid_name').loc[df.vid_name]
    assert pd.read_csv(f'{CACHE}/test_ids.csv').vid_name.tolist() == df.vid_name.tolist()
    keep = (md.n_frames.values > 0); df = df[keep].reset_index(drop=True); dur = (md.n_frames / md.fps).values[keep]
    lv = df[['takeoff', 'som', 'twist', 'pos']].values; src = df.source.values; rng = np.random.default_rng(0)
    eq = (lv[:, None, :] == lv[None, :, :]); PREF = np.cumprod(eq, 2).sum(2) / 4.0; UNORD = eq.sum(2) / 4.0
    def lifts(Sim, Lm, tol):
        out = []
        for i in range(len(df)):
            msk = src != src[i]
            if tol: msk &= np.abs(np.log(dur / dur[i])) <= np.log(1 + tol)
            c = np.where(msk)[0]
            if len(c): j = c[np.argmax(Sim[i, c])]; out.append((i, src[i], Lm[i, j] - Lm[i, c].mean()))
        return pd.DataFrame(out, columns=['q', 'video', 'lift']).set_index('q')
    def boot(v, x):
        u = np.unique(v); g = {k: x[v == k] for k in u}
        ms = [np.concatenate([g[k] for k in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]
    def cosm(X): X = np.asarray(X, np.float64)[keep]; X = X / np.linalg.norm(X, axis=1, keepdims=True); return X @ X.T
    tags = [t for t in ENC if os.path.exists(f'{CACHE}/test_{t}.npy')]
    SIM = {t: cosm(np.load(f'{CACHE}/test_{t}.npy')) for t in tags}; SIM['duration_only'] = -np.abs(dur[:, None] - dur[None])
    rows, pairs, Q = [], [], {}
    for hier, Lm in [('prefix', PREF), ('unordered', UNORD)]:
        for pool, tol in [('matched25', 0.25), ('unmatched', None)]:
            for k, S in SIM.items():
                q = lifts(S, Lm, tol); Q[(hier, pool, k)] = q
                rows.append(dict(hier=hier, pool=pool, encoder=k, n=len(q), lift=round(q.lift.mean(), 4), ci95=boot(q.video.values, q.lift.values)))
            for a, b, role in [(t, 'duration_only', 'H7') for t in ['vjepa2_L', 'vjepa2_H', 'vjepa2_g', 'videomae_B', 'videomae_L'] if t in tags] + \
                              [('vjepa2_L', 'videomae_L', 'H8'), ('vjepa2_g', 'dinov2_L', 'H9'), ('dinov2_L', 'clip_L', 'explor'), ('videomae_B_k400', 'videomae_B', 'explor')]:
                if a not in SIM or b not in SIM: continue
                x, y = Q[(hier, pool, a)], Q[(hier, pool, b)].loc[Q[(hier, pool, a)].index]; dd = (x.lift - y.lift).values
                pairs.append(dict(hier=hier, pool=pool, role=role, a=a, b=b, diff=round(float(dd.mean()), 4), ci95=boot(x.video.values, dd)))
    S_, P_ = pd.DataFrame(rows), pd.DataFrame(pairs)
    prim = S_[(S_.hier == 'prefix') & (S_.pool == 'matched25') & S_.encoder.isin(FG)]
    from scipy.stats import spearmanr
    rho = spearmanr([FG[e] for e in prim.encoder], prim.lift).correlation
    S_.to_csv(f'{OUT}/step41_lift.csv', index=False); P_.to_csv(f'{OUT}/step41_pairs.csv', index=False)
    json.dump(dict(stage='41', run=RUN, n_queries=int(len(df)), n_source_videos=int(df.source.nunique()), encoders=tags,
                   spearman_rank_vs_finegym=float(rho), prereg='claude_workspace/GATH_JEPA_Step41_PREREGISTRATION.md'), open(f'{OUT}/step41_completion.json', 'w'), indent=2)
    pd.set_option('display.width', 220); print(S_.to_string()); print(P_.to_string()); print('Spearman vs FineGym ranking:', round(rho, 3)); print('STEP 41 DONE', OUT)

STAGE = globals().get('STAGE', 'embed')
assert not os.path.exists(LOCK) or json.load(open(LOCK)).get('stage') == '41', 'writer lock held: ' + open(LOCK).read()
json.dump(dict(agent='Claude Code', stage='41', utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), open(LOCK, 'w'))
try:
    embed_stage(globals().get('TAGS', list(ENC))) if STAGE == 'embed' else eval_stage()
finally:
    if os.path.exists(LOCK) and json.load(open(LOCK)).get('stage') == '41': os.remove(LOCK); print('lock released')
