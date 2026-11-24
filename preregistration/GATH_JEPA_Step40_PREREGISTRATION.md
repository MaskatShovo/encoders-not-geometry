# Step 40: Pre-registration. Which pretraining produces action hierarchy? A controlled probe of 8 frozen encoders
Written 2026-11-21, before any Step 40 embedding exists.

## Question
Our protocol measures cross-video hierarchical retrieval, with duration controls. We use it to compare frozen encoders that differ in four ways:
- the pretraining objective: feature prediction, pixel reconstruction, image self-distillation, or language supervision;
- the use of labels: self-supervised vs Kinetics-supervised;
- temporal modelling: video vs per-frame image;
- scale: ViT-B, L, H and g.

## Encoders (official Hugging Face checkpoints; weights are fetched to the Colab VM only)

| Tag | Checkpoint | Family |
|---|---|---|
| vjepa2_L | facebook/vjepa2-vitl-fpc64-256 | video, feature prediction (existing embeddings) |
| vjepa2_H | facebook/vjepa2-vith-fpc64-256 | video, feature prediction |
| vjepa2_g | facebook/vjepa2-vitg-fpc64-256 | video, feature prediction |
| videomae_B | MCG-NJU/videomae-base | video, pixel reconstruction (existing for A/B) |
| videomae_L | MCG-NJU/videomae-large | video, pixel reconstruction |
| videomae_B_k400 | MCG-NJU/videomae-base-finetuned-kinetics | video, Kinetics-400 supervised |
| dinov2_L | facebook/dinov2-large | image, self-distillation (per frame, averaged) |
| clip_L | openai/clip-vit-large-patch14 | image, language-supervised (per frame, averaged) |

**Embedding rules:**
- **Video models:** mean of the last hidden state.
- **Image models:** the per-frame embedding averaged over the 16 frames. DINOv2 uses the pooler output; CLIP uses its image features.
- **Input:** the same stored 16×224×224 uint8 frame tensors used throughout the project.
- **Gate:** each encoder must embed the same clip twice with a max difference below 1e-3 (fp16).

## Data
- Tests A, B and C: 835 + 1,112 + 1,331 clips from 26 videos.
- No training and no PCA. Encoders are compared directly with cosine similarity.
- This is not model selection, so reusing the spent test sets is legitimate. The analysis is labelled as a frozen-encoder benchmark.

## Metric
- **Per test set:** cross-video HNS lift, unmatched and duration-matched (±25%), as in Steps 31–38.
- **Pooled statistic:** query-weighted mean over A, B and C.
- **Pooled CI:** a stratified video bootstrap (videos resampled within each test set; B = 2000, seed 0).
- **Controls:** the duration-only control and a random null.

## Hypotheses (confirmatory, all on the pooled duration-matched lift)
- **H4:** every video self-supervised encoder (vjepa2_L/H/g, videomae_B/L) exceeds the duration control, i.e. its CI for the difference lies above 0.
- **H5:** feature prediction beats pixel reconstruction at matched backbone size: vjepa2_L − videomae_L > 0, with the CI excluding 0.
- **H6 (descriptive):** within V-JEPA 2, lift does not decrease with scale (L ≤ H ≤ g). Three points can only be described, not tested.

**Exploratory (reported, not claimed):**
- video vs image encoders (vjepa2_L vs dinov2_L and clip_L);
- supervised vs self-supervised (videomae_B_k400 vs videomae_B);
- the unmatched pool.

## Integrity
- **Locking:** writer lock; embeddings are cached per encoder.
- **Recorded provenance:** each checkpoint's Hugging Face commit is recorded.
- **Failures:** if an encoder fails to load or fails its gate, it is reported as missing, not replaced.
