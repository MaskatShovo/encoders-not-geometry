# Encoders, not geometry

Code and pre-registrations for the paper **"Encoders, not geometry: a pre-registered study of temporal action hierarchy in frozen video representations"** (Maskat Ibne Wahid, BRAC University; under submission to *Pattern Recognition Letters*).

## Summary
- **Geometry:** hyperbolic and matched Euclidean heads are indistinguishable across six matched comparisons on FineGym, with a pre-registered equivalence margin. A synthetic depth study finds the same.
- **Encoders:** eight frozen encoders differ about 2.5-fold in how much action hierarchy they carry, roughly ten times the largest geometry effect.
- **Second domain:** on Diving48, feature prediction (V-JEPA 2) again beats pixel reconstruction (VideoMAE), and image models lose their FineGym lead.

## Repository layout
| Folder | Contents |
|---|---|
| `preregistration/` | Pre-registration documents, written before the corresponding test sets were scored. `SHA256SUMS.txt` lists hashes of the files in this release. |
| `code/` | One script per study step (`stepNN_*.py`), plus table and figure scripts (`phase4_*.py`). |
| `paper/` | LaTeX source (Elsevier `elsarticle`), bibliography, highlights and figures. |
| `results/` | Result tables included in this release. |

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
