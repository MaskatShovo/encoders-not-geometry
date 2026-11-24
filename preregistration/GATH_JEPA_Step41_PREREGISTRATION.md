# Step 41: Pre-registration. Replication of the 8-encoder hierarchy benchmark on Diving48
Written 2026-11-22, before any Diving48 file was downloaded or viewed.

## Why
Every FineGym result comes from one sport. Diving48 [Li et al., ECCV 2018] is a different domain that was built to reduce static and scene bias, so recognising its classes requires temporal reasoning.

Its 48 classes are combinations of four attributes: take-off, somersault, twist and flight position. This gives a 4-level hierarchy, deeper than FineGym's 3-level one.

## Data
- **Split:** the official Diving48 test split (about 2,337 segments).
- **Videos:** the RGB archive is downloaded to the Colab VM only. It goes to neither the PC nor Drive.
- **Source video:** the part of `vid_name` before the final underscore (the YouTube ID). Retrieval is cross-video: candidates come from other source videos only.
- **Duration:** segment length = (end_frame − start_frame) / fps.
- **Frames:** the Step 26AC sampler, 16 frames uniformly sampled and resized to 224×224. No frames are stored on Drive, only embeddings.

## Hierarchy (fixed now, from the official vocabulary file)
- Each class maps to a (take-off, somersault, twist, flight position) tuple, read from `Diving48_vocab.json`.
- **Score:** the number of leading levels shared, in the order take-off → somersault → twist → position, giving 0–4. The same class scores 4. The score is divided by 4.
- **Lift:** the score minus the candidate-pool mean, as in Step 40.
- **Secondary:** the unordered count of shared attributes (0–4) divided by 4. This is reported because the attribute order is a design choice.

## Encoders
The same 8 as Step 40, with the same checkpoints and the same pooling. The Kinetics-supervised VideoMAE is still included and still flagged as possibly domain-overlapping.

## Hypotheses (pooled duration-matched ±25% lift, video-bootstrap CI with B = 2000, seed 0)
- **H7:** every video self-supervised encoder exceeds the duration-only control (replicates H4).
- **H8:** V-JEPA 2-L − VideoMAE-L > 0 (replicates H5).
- **H9 (new, domain-contrast):** on Diving48, the best *video* self-supervised encoder (V-JEPA 2-g) exceeds DINOv2-L. This is predicted because Diving48 needs temporal information. If DINOv2 still wins, report that image features suffice even here.
- **Exploratory:**
  - the ranking agreement between FineGym and Diving48 (Spearman over the 8 encoders);
  - CLIP vs DINOv2;
  - the effect of scale.

## Integrity
- Scored once.
- The writer lock is used.
- The checkpoint commits and the download checksum are recorded.
- If the download link is dead or the vocabulary file is missing, stop and report. Do not substitute data.
