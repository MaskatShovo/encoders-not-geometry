# Step 39a: Pre-registration. Synthetic hierarchy depth and width × embedding dimension
Written 2026-11-21, before any Step 39a code was run.

## Question
Using the same oracle heads, loss and metric as Step 38: at what tree depth, branching and embedding dimension does a hyperbolic head beat its matched Euclidean twin? Where does FineGym (about 3 levels, branching about 4) sit on that map?

## Data (synthetic, fully specified)
- **Trees:** complete trees with branching b ∈ {3, 6} and depth L ∈ {2, 3, 4, 6} levels below the root.
- **Leaves used:** at most 256 per tree, drawn uniformly without replacement with seed 0.
- **Points:** 4 noisy points per leaf. Each point is generated as follows:
  - every node gets a random vector v ~ N(0, I_32);
  - a point is x = Σ v over its root-to-leaf path (root excluded) plus 0.5·N(0, I_32), then L2-normalised.
  - This mimics a pretrained encoder whose features carry the hierarchy additively.
- **Split:** 2 points per leaf for training and 2 for testing (all leaves seen; the oracle setting).

## Models (identical to Step 38 except for output dimension D)
- **D = 32:** `z = x + 0.25·MLP(x)`.
- **D = 2:** `z = Wx + 0.25·MLP(x)` (a linear projection plus the residual MLP).
- **Geometry:** Euclidean distance, or the Poincaré map (scale 0.70) with Poincaré distance.
- **Temperature:** learnable τ in both geometries, initialised to 0.1.

## Loss and training
- **Loss:** the Step 38 soft-target contrastive loss, with tree distance t = 2·(L − depth of the lowest common ancestor).
- **Training:** Adam, lr 1e-3, weight decay 1e-4, 300 full-batch epochs, seeds 0, 1, 2. No search.

## Metric
- **Hierarchical nearest-neighbour lift on test points:** score = depth of the lowest common ancestor ÷ L, minus the mean score over all other test points. Retrieval is among the other test points.
- **Primary statistic per cell (b, L, D):** the mean over seeds of (lift_hyp − lift_euc), and the seed range.
- **Baseline:** the raw input under cosine similarity.

## Decision rule (stated in advance)
- **Hyperbolic advantage:** a cell shows it if all 3 seeds have hyp − euc > 0.02.
- **Prediction:** an advantage at D = 2 that grows with depth and width; none at D = 32 for L ≤ 4.
- **If D = 32 also shows an advantage at large L:** the FineGym null is explained by its shallow tree.
- **If no advantage appears even at D = 2:** report that this loss and head family cannot exploit hyperbolic space. That would weaken the capacity explanation in the Discussion.

## Status
Synthetic data only, and no FineGym test set is touched. This is a mechanism study, labelled as supporting evidence.

## Amendment A1 (2026-11-21, after one smoke test, before the full grid)
- **What the smoke test showed:** it ran on b = 3, L = 2 only, for 30 epochs. The raw input alone already scored lift 0.82, a ceiling at which no geometry difference could appear.
- **Generator change:** node vectors are now scaled as N(0, I/(32·L)), so the total hierarchical signal norm is about 1 at every depth. The noise is now NOISE·N(0, I/32) with NOISE = 1.0, i.e. a norm of about 1.
- **How NOISE was chosen:** from the raw-input baseline lift only, among {0.5, 1.0, 1.5}. The baseline gives 0.46–0.63 across trees at NOISE = 1.0, so it is mid-range. The smoke test did print one hyp − euc value (0.0, for b = 3, L = 2 at the old noise level, both at the ceiling). The choice of NOISE used only the input baseline, not that value.
- **Everything else is unchanged.**
