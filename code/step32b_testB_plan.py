# Step 32b - Test B clip plan, identical policy to Step 30G (policy 30G-v1). No model, no embeddings.
import os, json, glob, hashlib, datetime, cv2, numpy as np, pandas as pd
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
lockB = pd.read_csv(f'{R}/finegym_step32a_test_set_B_lock.csv')
VID = f'{ROOT}/data/finegym/independent_test_videos_B'
mapping = pd.read_csv(f'{R}/finegym_complete_hierarchy_mapping.csv')
ann = json.load(open(f'{ROOT}/data/finegym/finegym_annotation_info_v1.1.json'))
dev = pd.read_csv(f'{R}/finegym_expanded_corrected_timestamps.csv')
testA = pd.read_csv(f'{R}/finegym_step30F_test_set_lock.csv')
B = set(lockB.video_id)
overlap = B & (set(dev.video_id) | set(testA.video_id))
assert not overlap, f'overlap with dev/test A: {overlap}'
gym99 = mapping[mapping['split'].astype(str).str.contains('Gym99', case=False)].copy()
gym99['video_id'] = gym99.element_id.astype(str).str.split('_E_').str[0]
src = gym99[gym99.video_id.isin(B)].copy()
assert src.groupby('element_id').element_class.nunique().max() == 1
src = src.drop_duplicates('element_id').sort_values(['video_id', 'parent_event_id', 'element_id'])
assert set(src.video_id) == B, f'missing annotation coverage: {B - set(src.video_id)}'
# eligibility (identical to 30G)
ev = []
for (v, p), g in src.groupby(['video_id', 'parent_event_id']):
    c = g.element_class.value_counts(); ev.append(dict(video_id=v, parent_event_id=p, eligible=len(c) >= 2 and c.max() >= 2,
                                                       potential_queries=int(c[c >= 2].sum()) if (len(c) >= 2 and c.max() >= 2) else 0))
ev = pd.DataFrame(ev)
plan = src.merge(ev[ev.eligible][['video_id', 'parent_event_id']], on=['video_id', 'parent_event_id'], validate='many_to_one')
# video durations (metadata only)
dur = {}
for r in lockB.itertuples():
    cap = cv2.VideoCapture(f'{VID}/{r.file_name}'); fps = cap.get(cv2.CAP_PROP_FPS); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
    dur[r.video_id] = n / fps if fps > 0 else float('nan')
# timestamps (dict-keyed segments; event start + relative boundaries)
rows = []
for r in plan.itertuples():
    rest = r.element_id[len(r.video_id) + 1:]; ek = rest[:rest.index('_A_')]; sk = rest[rest.index('_A_') + 1:]
    E = ann[r.video_id][ek]; es, ee = map(float, E['timestamps'][0]); seg = E['segments'][sk]
    rs = min(float(t[0]) for t in seg['timestamps']); re_ = max(float(t[1]) for t in seg['timestamps'])
    a0, a1 = es + rs, es + re_
    err = '' if (0 <= rs < re_) else 'bad_relative'
    if a1 > ee + 0.1: err += ' beyond_event'
    if a1 > dur[r.video_id] + 0.1: err += ' beyond_video'
    rows.append(dict(element_id=r.element_id, video_id=r.video_id, parent_event_id=r.parent_event_id, element_class=int(r.element_class),
                     event_class=getattr(r, 'event_class', None), split=r.split, event_key=ek, segment_key=sk, event_start=es, event_end=ee,
                     absolute_start=a0, absolute_end=a1, duration_seconds=round(a1 - a0, 4), video_duration=dur[r.video_id],
                     timestamp_valid=err == '', timestamp_error=err.strip()))
P = pd.DataFrame(rows)
lab = P.groupby(['video_id', 'parent_event_id', 'element_class']).element_id.transform('size')
P['query_eligible'] = lab >= 2
print('INVALID TIMESTAMPS:', int((~P.timestamp_valid).sum())); print(P[~P.timestamp_valid].to_string()[:1500])
P = P.sort_values(['video_id', 'absolute_start', 'element_id']).reset_index(drop=True)
OUT = f'{R}/finegym_step32b_testB_plan'; os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f'{OUT}/test_B_clip_plan.csv'), 'Test B plan already frozen - do not overwrite'
P.to_csv(f'{OUT}/test_B_clip_plan.csv', index=False); ev.to_csv(f'{OUT}/test_B_event_eligibility.csv', index=False)
s = dict(stage='32b', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), policy='30G-v1 (all deduplicated Gym99 elements in eligible parent events; no cap; no model scores)',
         clips=len(P), valid_timestamps=int(P.timestamp_valid.sum()), eligible_parent_events=int(ev.eligible.sum()),
         eligible_queries=int(P.query_eligible.sum()), per_video=P.groupby('video_id').size().to_dict(),
         plan_sha256=hashlib.sha256(open(f'{OUT}/test_B_clip_plan.csv', 'rb').read()).hexdigest(),
         no_overlap_with_dev_or_testA=True, sealed=True)
json.dump(s, open(f'{OUT}/step32b_completion.json', 'w'), indent=2)
print(json.dumps(s, indent=1))
