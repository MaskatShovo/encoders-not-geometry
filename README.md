# Encoders, not geometry

Code and pre-registrations for the paper **"Encoders, not geometry: a pre-registered study of temporal action hierarchy in frozen video representations"** (Maskat Ibne Wahid, BRAC University; under submission to *Pattern Recognition Letters*).

## Summary
All findings concern lightweight heads trained on frozen encoder features.
- **Geometry:** across six matched comparisons on FineGym, hyperbolic heads show no consistent advantage over their Euclidean twins. All point estimates are within 0.02, and the signs are mixed.
  - The pre-registered label-supervised comparison meets its pre-registered equivalence margin of ±0.03.
  - The other comparisons are not equivalence tests. One shows a small hyperbolic advantage, and two are too uncertain to call either way.
  - A synthetic depth study finds no hyperbolic advantage either.
- **Encoders:** eight frozen encoders differ about 2.5-fold in how much action hierarchy they carry. That spread is roughly ten times the largest observed geometry difference.
  - The V-JEPA 2 checkpoints exceed the VideoMAE checkpoints of equal backbone size.
  - These are released checkpoints that also differ in pretraining data, compute and recommended frame count, so this does not isolate the pretraining objective.
- **Second domain:** on Diving48, V-JEPA 2-L again exceeds VideoMAE-L, and frame-averaged image models lose their FineGym lead.

## Repository layout
| Folder | Contents |
|---|---|
| `preregistration/` | Pre-registration documents, written before the corresponding test sets were scored. `SHA256SUMS.txt` lists hashes of the files in this release. |
| `code/` | One script per study step (`stepNN_*.py`), plus table and figure scripts (`phase4_*.py`). |
| `paper/` | LaTeX source (Elsevier `elsarticle`), bibliography, highlights and figures. |
| `results/` | Result tables, paired comparisons, completion records and run logs for every step from 30G to 41, copied unchanged from the original run folders (folder names carry UTC timestamps). Large binary files (embeddings, checkpoints) are not included. |

## Main steps
| Step | Script | What it does |
|---|---|---|
| 30H–30I | `step30H_extract.py`, `step30I_embed.py` | Frame extraction and frozen V-JEPA 2 embeddings |
| 31–35 | `step31_*` … `step35_*` | Sealed Test A/B evaluation, context windows, containment (TCH) heads |
| 36 | `step36_duration_matched.py` | Duration-matched candidate pool |
| 37 | `step37_videomae.py` | VideoMAE comparison |
| 38 | `step38a_testC.py`, `step38_oracle.py` | Sealed Test C and label-supervised oracle heads |
| 39a | `step39a_synthetic_depth.py` | Synthetic tree depth/width study |
| 40 | `step40_encoder_benchmark.py` | Eight-encoder benchmark on FineGym |
| 41 | `step41_diving48.py` | Eight-encoder replication on Diving48 |

## Notes on the results folders
- `finegym_step40_encoder_benchmark_20261122T010404Z` is a superseded 7-encoder run; the CLIP embedding call was fixed and the final 8-encoder run is `..._20261122T012006Z`. Both are kept for transparency.
- Test-set use: each test set's primary geometry evaluation was run once (Test A: step 31; Test B: step 35; Test C: step 38). Later frozen-encoder analyses (steps 36, 37, 40) reuse these sets; see the paper for details.

## Running
The scripts were written for Google Colab (T4 GPU) with Google Drive mounted at `/content/gdrive_verified`. Edit the path constants at the top of each script to match your setup. Main dependencies: Python 3.10+, PyTorch, Hugging Face `transformers`, NumPy, pandas, scikit-learn, decord/OpenCV.

## Data
No dataset files are redistributed here. Obtain them from their official sources:
- **FineGym:** Shao et al., CVPR 2020 — https://sdolivia.github.io/FineGym/
- **Diving48:** Li et al., ECCV 2018 — http://www.svcl.ucsd.edu/projects/resound/dataset.html

## License
Code: MIT (see `LICENSE`). Paper text and figures in `paper/`: © the author, all rights reserved until publication.

## Citation
See `CITATION.cff`. The citation will be updated with the journal reference once the paper is published.
