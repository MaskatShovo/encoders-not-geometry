# GATH-JEPA Plan v3: Strengthening for Publication (written 2026-11-13, before any v3 analysis was run)

Lead: Maskat Ibne Wahid. Research guide: Claude Code (AI assistant; must be disclosed in the paper).
Goal: turn the replicated negative result into a paper suitable for a good venue. We do this by removing the main objections: duration confound, single encoder, light heads only, and a shallow hierarchy.

## Rules carried over
- Tests A and B are **spent for model selection**. New analyses on them are allowed only if they are labelled **exploratory/post hoc** in the paper. No new model may be selected or tuned using them.
- Any new *trained* model (Step 38) needs a new sealed **Test C**, scored once.
- One writer at a time (lock file). Every stage ends with a handoff, and all outputs go to Drive.

## Step 36: Duration-matched hierarchy lift (EXPLORATORY, Tests A + B)
- **Question:** how much hierarchy does each representation retrieve beyond what clip duration alone explains?
- **Method:**
  - Use the same cross-video HNS lift as the frozen protocol.
  - Restrict each query's candidate pool to clips from other videos whose duration is within ±25% of the query's (|log(d_c/d_q)| ≤ log 1.25).
  - Measure chance within that same matched pool.
  - Drop queries that have no matched candidate, and report how many were dropped.
- **Sensitivity:** repeat with ±10% and ±50%.
- **Expected sanity check:** the duration-only control should fall to about 0 lift in the matched pool. If it does not, the matching is too loose, and we report that.
- **Report:** lift, 95% video-bootstrap CI (B = 2,000, seed 0) and a random null ×200 for every representation; paired frozen-vs-PCA and TCH-hyp-vs-TCH-euc.
- **Side output:** a cache of the Test A and Test B embedding matrices (`.npy`) on Drive, so later steps avoid slow per-file Drive reads.

## Step 37: Second self-supervised encoder (Tests A + B, frozen encoders only, no training)
- **Encoder:** VideoMAE (a public Hugging Face checkpoint pretrained self-supervised without labels; the exact checkpoint id and sha are fixed before running). It runs on the already-extracted 16×224×224 frame tensors.
- **Embedding:** mean of the last hidden state, the same pooling as V-JEPA 2.
- **Pipeline:** the same evaluation, plus a PCA-32 fitted on development-train only.
- **Status:** these are not model-selection decisions, so evaluating on A and B is legitimate. We still label it as a secondary encoder analysis.
- **Question:** is "frozen self-supervised encoders carry cross-video hierarchy above duration" true beyond V-JEPA 2?

## Step 38: Supervised oracle heads, hyperbolic vs Euclidean (NEW sealed Test C)
- **Models:** 32→64→32 residual heads on PCA-32, trained on development-train **with** hierarchy labels.
  - Hyperbolic: Poincaré, with a hierarchical triplet/contrastive loss whose margin scales with tree distance.
  - Euclidean: matched, with identical loss, data and seed.
- **Hyperparameters:** fixed in advance, no search.
- **Question:** if hyperbolic does not beat Euclidean even with hierarchy supervision, the paper's geometry conclusion holds for the supervised case too.
- **Test C:** unused FineGym videos (the count is decided by availability). Its frames and embeddings must pass the same bit-exact gate. It is sealed before Step 38 training starts and scored once.
- **Primary comparison:** oracle-hyp − oracle-euc cross-video lift, with a video-bootstrap CI. Secondary: both oracles vs frozen.

## Step 39 (optional, only if 36–38 are complete): Second dataset with a deeper hierarchy
- **Candidate datasets:** Breakfast or Assembly101. Choose after checking the licence, the download size (it must fit on Drive) and the annotation depth.
- **Tests:** the Discussion's prediction that hyperbolic helps only on deeper or wider trees.

## Venue plan
- **Primary:** a journal or main conference that values rigorous negative results (for example Pattern Recognition Letters, WACV or BMVC), submitted after Steps 36–38.
- **Optional:** a non-archival workshop (for example NeurIPS "I Can't Believe It's Not Better") with the current results. Only a non-archival one, so it does not count as dual publication.
- **Paper requirements:** disclose the use of AI assistants, and acknowledge earlier contributors.
