# GATH-JEPA Research Plan v2 (pre-registered 2026-11-11, before any Phase 3 result exists)

Coordinator: Maskat Ibne Wahid. Plan author: Claude Code, acting as supervisor at the coordinator's request.
Working folder: `GATH_JEPA_personal` (private). The shared `GATH_JEPA` is never written.

## 1. What we already know (Steps 30–31, locked test A, 6 videos)
- Frozen V-JEPA 2 preserves coarse action hierarchy across videos. Cross-video HNS lift is 0.23, against a null of about 0 and a duration control of 0.14.
- Hyperbolic geometry (Step 29A) gives **no** advantage: hyperbolic − Euclidean = +0.004. Its Poincaré radii are nearly constant (≈0.59), so radius encodes nothing.
- The self-supervised temporal residual training (29A) adds nothing over PCA-32.
- Same-video comparisons double every score (a video/routine confound).

## 2. Core idea (the novel contribution)
**Temporal Containment as free hierarchy supervision.** A short clip is temporally *contained in* a longer window, and that window is contained in a still longer one. Containment is a partial order, like the action hierarchy (element ⊂ set-level context ⊂ routine). We can get it **without any labels**, from time alone.

**Proposed model, the Temporal Containment Hyperbolic head (TCH):**
- **Input:** frozen V-JEPA 2 embeddings at 3 temporal scales around each anchor time, with windows of about 2 s, 8 s and 32 s. All three use the exact Step 26AC/26AF pipeline, with 16 frames per window.
- **Encoder:** a small MLP mapping into the Poincaré ball (the same capacity as 29A).
- **Self-supervised objectives, using no action, set or apparatus labels:**
  1. *Entailment-cone containment:* each longer window must lie closer to the origin, with the shorter window inside its hyperbolic entailment cone.
  2. *Radius ordering:* radius(2 s) > radius(8 s) > radius(32 s), with a margin.
  3. *Temporal prediction:* predict the next short clip from the current one, as in 29A.
  4. *Anti-collapse:* a variance/rank regularizer (Step 28 showed the risk of collapse).
- **Matched Euclidean control:** the same network, losses and data, with "radius" replaced by vector norm in Euclidean space and cones replaced by an angular containment margin. This makes the geometry comparison fair.

## 3. Hypotheses (decided now)
- **H1 (geometry is used):** on held-out data, the TCH radius increases with temporal scale and correlates with hierarchy depth. Spearman between radius and window scale > 0.5.
- **H2 (hierarchy):** TCH improves cross-video HNS lift over (a) frozen V-JEPA 2, (b) PCA-32, and (c) the matched Euclidean control. The 95% video-bootstrap CI of each paired difference must exclude 0 on Test B.
- **H3 (not a confound):** any H2 gain holds after the duration-only control and in the cross-video pool.
- **Null result policy:** if H2 fails, we report that temporal containment does not induce transferable action hierarchy at this scale. That is a valid paper result.

## 4. Data discipline
- **Development:** the 6 development videos (383 clips plus multi-scale windows). Train on the 3 train videos and choose hyperparameters on the 3 validation videos only.
- **Test A** (6 videos, used once in Step 31): already consumed. It may be reported for continuity but never used for selection.
- **Test B (NEW, sealed):** the 10 backup FineGym videos selected without model scores in Step 30B. Clip selection uses the same 30G policy. Frames and embeddings are prepared, then sealed until the TCH and Euclidean models are frozen. Each is scored ONCE with the frozen Phase 2 protocol plus H1 metrics.
- No labels in training. Labels only in evaluation.

## 5. Steps
- **32:** Test B data. Server-side copy of the 10 backup videos, md5 verification, a 30G-style clip plan, frame extraction (CPU) and V-JEPA embeddings (T4). Sealed.
- **33:** multi-scale window features (2 s / 8 s / 32 s) for development and Test B videos (T4). Reproduction gate against existing 2 s-equivalent embeddings where applicable.
- **34:** train TCH and the matched Euclidean control on development train videos; select on development validation videos; freeze checkpoints and hash them.
- **35:** single locked evaluation on Test B. Report H1–H3, per video, video-macro, bootstrap CIs, nulls and controls.
- **36:** paper write-up. Story: confound-aware hierarchy evaluation plus the temporal-containment result.

## 5a. Amendment A1 (2026-11-12, BEFORE any Phase 3 training or result)
Reason: compute budget. CPU video decoding runs at about 7–9 clips/min, so the 2 s / 8 s / 32 s design (about 4,500 windows) would need 9 h or more.

Change: use **two temporal scales**.
- **Child:** the existing annotated clip embeddings (already extracted, so no new decoding).
- **Parent:** a **32 s context window** on a fixed, label-free grid.
  - Windows are 32 s long, start every 16 s, and cover each video's annotated span.
  - Each clip's parent is the grid window whose center is nearest the clip's center, with the clip fully contained in the window.
  - Frames use the same verbatim 16-frame sampler and V-JEPA 2 pipeline.
- **No labels.** Window placement depends only on time, never on action, set or apparatus labels. The span bounds use event timestamps only to avoid embedding empty broadcast time; this is noted as a limitation.
- **Hypotheses H1–H3 are unchanged.** H1 radius ordering is tested as radius(clip) > radius(32 s window).
- **Estimated windows:** about 110 for development and about 410 for Test B, roughly 1–1.5 h total.

## 6. Success criteria for "publishable"
- All steps reproducible from saved code and hashes.
- H1–H3 decided by pre-registered tests on Test B.
- Honest reporting either way, with the limitations of 16 total test videos and a beam/bars-heavy apparatus mix stated.
