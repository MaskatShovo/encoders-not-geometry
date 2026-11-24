# Phase 4 - READ-ONLY verification of Step 31 (Test A) + Step 35 (Test B) outputs, then combined paper tables.
# Runs NO evaluation. Reads existing CSV/JSON only. Writes ONLY a new folder results/finegym_phase4_tables_<RUN>/.
import os, json, glob, hashlib, datetime
import pandas as pd
ROOT = '/content/gdrive_verified/MyDrive/GATH_JEPA_personal'; R = f'{ROOT}/results'
RUN = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); OUT = f'{R}/finegym_phase4_tables_{RUN}'
A = f'{R}/finegym_step31_test_20261110T175609Z'; B = f'{R}/finegym_step35_testB_20261112T180039Z'
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
print('Test A files:', sorted(os.listdir(A))); print('Test B files:', sorted(os.listdir(B)))
# ---- verification of Test B against handoff ----
cB = json.load(open(f'{B}/step35_completion.json'))
mB = pd.read_csv(f'{B}/testB_hierarchy_metrics.csv'); pB = json.load(open(f'{B}/testB_paired_differences.json')); hB = json.load(open(f'{B}/testB_H1.json'))
cv = mB[mB.pool == 'cross_video'].set_index('representation').lift
expect = {'frozen_vjepa2_cosine': 0.2536, 'pca32_cosine': 0.2467, 'duration_only_control': 0.1406, 'tch_hyperbolic_geodesic': 0.1852, 'tch_euclidean_distance': 0.2032}
chk = {f'B_lift_{k}': abs(cv[k] - v) < 1e-3 for k, v in expect.items()}
chk['B_status_complete'] = cB.get('status') == 'COMPLETE'; chk['B_scored_once'] = cB.get('scored_once') is True
chk['B_preflight_all_true'] = all(cB['preflight'].values())
chk['B_H1_hyp'] = abs(hB['hyperbolic']['spearman_radius_vs_scale'] - 0.7048) < 1e-3
chk['B_H3_diff'] = abs(pB[0]['mean_diff'] + 0.0180) < 1e-3
chk['no_writer_lock'] = not os.path.exists(f'{R}/GATH_JEPA_ACTIVE_WRITER.lock')
print(json.dumps(chk, indent=1)); assert all(chk.values()), 'VERIFICATION FAILED - stop and report'
# ---- Test A tables (locate files by pattern) ----
mA_p = sorted(glob.glob(f'{A}/*hierarchy_metrics*.csv')); sA_p = sorted(glob.glob(f'{A}/*sibling*.csv')); pA_p = sorted(glob.glob(f'{A}/*paired*.json'))
print('Test A metric files:', mA_p, sA_p, pA_p)
mA = pd.read_csv(mA_p[0]); mA['test_set'] = 'A'; mB['test_set'] = 'B'
cols = ['test_set', 'pool', 'representation', 'lift', 'lift_ci95', 'video_macro_lift', 'elem_top1', 'set_top1', 'app_top1']
T1 = pd.concat([mA, mB])[[c for c in cols if c in mA.columns or c in mB.columns]]
wide = T1[T1.pool == 'cross_video'].pivot_table(index='representation', columns='test_set', values='lift').round(4)
sA = pd.read_csv(sA_p[0]); sA['test_set'] = 'A'; sB = pd.read_csv(f'{B}/testB_sibling_top1.csv'); sB['test_set'] = 'B'; T2 = pd.concat([sA, sB])
pairsA = json.load(open(pA_p[0])) if pA_p else []
T3 = pd.DataFrame([dict(test_set=t, a=p['a'], b=p['b'], mean_diff=round(p['mean_diff'], 4), ci95=p['ci95_video_bootstrap'],
                        ci_excludes_0=(p['ci95_video_bootstrap'][0] > 0 or p['ci95_video_bootstrap'][1] < 0)) for t, ps in [('A', pairsA), ('B', pB)] for p in ps])
T4 = pd.DataFrame([dict(test_set='B', geometry=g, **{k: v for k, v in hB[g].items()}) for g in hB])
os.makedirs(OUT, exist_ok=False)
for n, d in [('table1_hierarchy_lift_long.csv', T1), ('table1b_cross_video_lift_wide.csv', wide), ('table2_sibling_top1.csv', T2), ('table3_paired_differences.csv', T3), ('table4_H1_radius.csv', T4)]:
    d.to_csv(f'{OUT}/{n}', index=(n == 'table1b_cross_video_lift_wide.csv'))
json.dump(dict(stage='phase4-tables', utc=RUN, read_only_verification=chk, sources={'A': A, 'B': B},
               source_sha256={os.path.basename(p): sha(p) for p in mA_p + sA_p + pA_p + [f'{B}/testB_hierarchy_metrics.csv', f'{B}/testB_paired_differences.json', f'{B}/testB_H1.json']},
               evaluation_rerun=False), open(f'{OUT}/phase4_tables_completion.json', 'w'), indent=2)
print(wide.to_string()); print(T3.to_string()); print('PHASE4 TABLES SAVED', OUT)
