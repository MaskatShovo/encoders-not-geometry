# GATH-JEPA Step 38: Pre-registration (frozen before any Step 38 training)
Written 2026-11-21, after Test C was sealed (Step 38a, 22:47 UTC) and before any Step 38 model exists.
Test C has not been looked at or scored. Every choice below is fixed. No hyperparameter search is allowed.

## Question
When hierarchy labels are given (an "oracle" upper bound), does a hyperbolic (Poincaré) head retrieve the
FineGym event→set→element hierarchy across videos better than a matched Euclidean head?

## Data
- **Training:** development clips with `pilot_split == train` from `results/finegym_expanded_corrected_timestamps.csv`. These cover only beam and bars.
- **Dev-val:** the remaining development clips. Used only as a sanity report, never for selection or early stopping.
- **Test C:** `results/finegym_step38a_testC/test_C_clip_plan.csv` (10 videos, 1,331 clips, 478 eligible queries). Scored ONCE.
- **Input:** frozen V-JEPA 2 mean embedding → frozen Step 28F PCA-32 (L2 → centre/project → L2). This is the same input used by every earlier head.

## Labels and tree distance
- **Labels:** element = Gym99 class; set from `gym99_categories.txt`; apparatus = set if set < 10, otherwise set // 10 (same as Steps 31–37).
- **Tree distance t(i,j):** 0 for the same element, 2 for the same set, 4 for the same apparatus, 6 otherwise. These are hop counts in the element→set→apparatus→root tree.

## Models (identical except for geometry)
- **Head:** `z = x + 0.25 * MLP(x)`, with MLP = Linear(32,64)–GELU–Linear(64,32). Same initialisation seed for both heads.
- **Euclidean output:** z in R^32. Distance d = ‖a − b‖₂.
- **Hyperbolic output:** the Step 29A map u = tanh(‖0.7z‖)·0.7z/‖0.7z‖ into the Poincaré ball. Distance d = Poincaré distance.
- **Temperature:** both heads have one learnable log-temperature, initialised to log 0.1. This lets each geometry choose its own distance scale, so neither is favoured by a hand-set margin.

## Loss (identical for both heads)
Hierarchical soft-target contrastive loss over the full training batch:
- For each anchor i: target p_ij ∝ exp(−t(i,j)) over j ≠ i, and prediction q_ij = softmax_j(−d(i,j)/τ) over j ≠ i.
- Loss = mean over i of CE(p_i, q_i).
- Pairs from the same source video are KEPT in training. Evaluation is cross-video only.

## Training (fixed)
- **Optimiser:** Adam, lr 1e-3, weight decay 1e-4.
- **Schedule:** full batch, 300 epochs, no early stopping.
- **Seeds:** 0, 1, 2, 3, 4, with both heads trained on each seed.
- **Device:** CPU, float64 Poincaré distance.
- **Checkpoints:** `models/finegym_step38_oracle_{euclidean,hyperbolic}_seed{k}.pt` with sha256 recorded. The models must exist only AFTER this file's sha is written into the run's completion json.

## Evaluation on Test C (single run)
- **Metric:** cross-video HNS lift, exactly as in Steps 31/35, scored on each seed's similarity matrix.
  - **Primary statistic:** the per-query lift averaged over the 5 seeds.
  - **CI:** 95% video bootstrap with B = 2000, seed 0.
- **Representations:**
  - oracle_hyperbolic and oracle_euclidean (seed-averaged);
  - frozen V-JEPA 2, PCA-32 and duration-only;
  - random null ×200;
  - Step 29A and Step 34 TCH heads (secondary, for continuity).
- **Pools:** the unmatched pool is PRIMARY. The duration-matched ±25% pool from Step 36 is SECONDARY.

## Comparisons
- **Primary:** oracle_hyperbolic − oracle_euclidean, paired by query, with a video-bootstrap CI.
- **Secondary:**
  - each oracle − frozen;
  - each oracle − PCA-32;
  - frozen − duration on Test C (a replication of Steps 31/35/36);
  - per-seed hyp − euc differences, to show seed spread.
- **Subset analysis (secondary):** queries whose apparatus appears in development (beam/bars) vs not. The heads never saw other apparatus.

## Decision rules (stated before seeing results)
- **Primary CI entirely > 0:** hyperbolic helps under supervision.
- **Primary CI entirely < 0:** Euclidean is better.
- **Primary CI within ±0.03:** practically equivalent; geometry does not matter at this tree depth.
- **Otherwise:** inconclusive. Report as such.
- **Oracle vs frozen:** if an oracle does not beat frozen V-JEPA 2 on Test C, report it as "label supervision on 2 apparatus does not transfer".
- **No re-runs on Test C:** results are not re-run after looking, whatever the outcome.

## Integrity
- Take the writer lock.
- Assert that `step38a_completion.json` status is SEALED, and that no `models/finegym_step38*` existed before training.
- Record the sha256 of this file, the Test C plan and the lock files in the completion json.
