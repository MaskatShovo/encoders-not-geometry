# GATH-JEPA HANDOFF SNAPSHOT

Research lead/coordinator: Maskat Ibne Wahid. Working agent: Claude Code (claude-opus-5-5). Date: 2026-11-11.

## IMPORTANT: working folder changed
All work now happens in the PRIVATE copy **`GATH_JEPA_personal`** (Drive folder id 1VDPKo87bvBcUtqV9gm3vbTPoU0vdn6RS, owner-only), at the Colab path `/content/gdrive_verified/MyDrive/GATH_JEPA_personal`. The original shared `GATH_JEPA` was left untouched. It holds everything up to Phase 2 but NOT Step 31.
- The copy has 2,941 files, verified by md5, with 0 problems.
- Absolute paths written inside older JSON/CSV files still say `/MyDrive/GATH_JEPA/`. Map them to `/MyDrive/GATH_JEPA_personal/`.

## Latest verified milestone: Step 31 COMPLETE (single locked test evaluation, scored ONCE)
- Gate run `20261110T175144Z`: `results/finegym_step31_gate_20261110T175144Z/`
- Test run `20261110T175609Z`: `results/finegym_step31_test_20261110T175609Z/`, containing:
  - `step31_completion.json`
  - `test_hierarchy_metrics.csv`
  - `test_query_level.csv`
  - `test_sibling_top1_270.csv`
  - `test_paired_differences.json`
  - `step31_code.py`
- Code: `D:\Second Project\step31_locked_test_eval.py`

**Gate:**
- All preflight hashes passed: frozen protocol eaac13a6…, plan, query manifest, category files and PCA npz.
- The Step 29A checkpoints loaded with `strict=True`.
- The old development validation results were reproduced exactly: frozen 33/77, PCA 32/77, 29A Euclidean 32/77, 29A hyperbolic geodesic 31/77, hyperbolic cosine 33/77. Hyperbolic radii were 0.579–0.602.

**Erratum (development only):** the Phase 2 development run applied PCA to un-normalized embeddings, but Step 28F and 29A L2-normalize first. The corrected development table is in the gate folder. The metric definitions and the frozen protocol are unchanged.

**Test coverage:** 835 clips, 6 videos, 13 sets, 64 elements, across bars 452, beam 372 and floor 11. Development had no floor clips.

## Locked test results

**Primary metric: cross-video HNS lift (95% CI = bootstrap over the 6 test videos):**

| Representation | Lift | 95% CI | Element top-1 | Set top-1 | Apparatus top-1 |
|---|---|---|---|---|---|
| Frozen V-JEPA 2 (1024-d) | 0.228 | [0.145, 0.302] | 0.145 | 0.404 | 0.817 |
| PCA-32 (train-only, saved) | 0.263 | [0.186, 0.310] | 0.177 | 0.446 | 0.848 |
| Step 29A Euclidean | 0.258 | [0.184, 0.306] | 0.171 | 0.437 | 0.848 |
| Step 29A hyperbolic (geodesic) | 0.262 | [0.189, 0.310] | 0.175 | 0.448 | 0.846 |
| Step 29A hyperbolic (cosine ablation) | 0.263 | [0.188, 0.308] | 0.174 | 0.450 | 0.848 |
| Duration-only control | 0.139 | [0.122, 0.156] | 0.110 | 0.316 | 0.671 |
| Random null (×200) | 0.002 | [−0.021, 0.022] | – | – | – |

**Same-video, other-routine pool:** every representation gets lift ≈ 0.45 (element top-1 ≈ 0.36–0.38), which is a large video/routine confound.

**Within-event sibling top-1 (Step 30G frozen protocol, 270 queries, chance 10.7%):**

| Representation | Correct | Top-1 | Video-macro |
|---|---|---|---|
| Frozen V-JEPA 2 | 115/270 | 0.426 | 0.423 |
| PCA-32 | 102/270 | 0.378 | 0.374 |
| 29A Euclidean | 103/270 | 0.381 | 0.376 |
| 29A hyperbolic (geodesic) | 104/270 | 0.385 | 0.374 |
| 29A hyperbolic (cosine) | 105/270 | 0.389 | 0.382 |

**Paired differences (cross-video lift; mean [95% video-bootstrap CI]):**

| Comparison | Mean difference | 95% CI |
|---|---|---|
| Hyperbolic geodesic − Euclidean | +0.004 | [−0.000, 0.008] |
| Hyperbolic geodesic − hyperbolic cosine | −0.001 | [−0.003, 0.001] |
| 29A Euclidean − PCA-32 | −0.005 | [−0.008, 0.000] |
| Frozen V-JEPA − PCA-32 | −0.035 | [−0.061, 0.004] |
| Frozen V-JEPA − duration-only | +0.089 | [0.005, 0.167] |

## Scientific conclusions (6 independent test videos, so keep claims modest)
1. **Pretrained V-JEPA 2 preserves real coarse hierarchy** on unseen videos: about 0.23 lift above chance, against a null of about 0, and clearly above the duration-only control. It works mainly at the apparatus and set level. Cross-video element-level identity is weak (top-1 about 15–18%).
2. **Hyperbolic geometry gives no measurable advantage.** Geodesic and cosine scoring of the same hyperbolic embeddings are indistinguishable, and hyperbolic vs Euclidean differs by +0.004. This is consistent with the near-constant Poincaré radii (about 0.59): the model effectively behaves like a sphere. It is a negative finding, valid as a result.
3. **The Step 29A self-supervised temporal training adds nothing over its PCA-32 initialization** (−0.005). The learned residuals are tiny.
4. **The two metrics disagree on frozen vs compact representations.** Compact 32-d representations score slightly higher on cross-video hierarchy, while frozen 1024-d V-JEPA is best on within-event sibling discrimination (42.6% vs about 38%). The cross-video difference CI includes 0.
5. **Large source-video confound:** same-video lift (about 0.45) is roughly 2× the cross-video lift.
6. **Duration is a meaningful but weaker cue on the test set** (0.14 vs 0.23 for V-JEPA). Its control was frozen in advance.
7. **Limitations:**
   - 6 test videos.
   - Mostly beam and bars, with floor n=11 and no vault.
   - Validation data was reused heavily during development.
   - Duration-only nearest neighbours have ties, broken by index.
   - The six test videos are now USED. Any method changed from here on needs a NEW untouched test set; the 10 backup videos from Step 30B are candidates.

## Next steps (coordinator to decide)
- **Phase 3:** design a model that targets what failed here. Hyperbolic radii should carry hierarchy depth, for example through a radius/entailment objective or multi-scale temporal prediction. Develop it on development data only, and pre-register a new protocol with a NEW test set built from the backup videos.
- **Alternatively, strengthen the evidence first:** extract the 10 backup videos as a second locked test set.
- **Write-up:** the current results support a defensible analysis paper on hierarchy evaluation and confounds in video SSL representations, rather than a "hyperbolic wins" paper.

Safe for another agent to take over: YES (no lock held).
