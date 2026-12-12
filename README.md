# Data leakage in bowel sound detection: a subject-independent benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25120319.svg)](https://doi.org/10.5281/zenodo.25120319)

Code, split definitions and results for the paper

> S. Biswas, "Data leakage in bowel sound detection: A subject-independent benchmark of four detectors," submitted to IEEE EMBC 2027.

The benchmark evaluates four frame-level bowel sound detectors on the public dataset of Ficek et al. (2021) under three protocols: the official train/test split, a random 85/15 clip split, and leave-one-subject-out (LOSO) over 18 subjects.

## Main findings

- **Subject q duplicates subject b.** All 119 q clips match a b clip (waveform correlation ≥ 0.9999). In the original official split, 36 of 321 test clips have their copy in training, and those clips score 0.07–0.17 higher F1. All main analyses keep b and remove q (1,487 clips, 18 subjects).
- **Accuracy on unseen subjects is lower.** Frame F1 is 0.70–0.73 on the official split but the median per-subject F1 is 0.60–0.64 under LOSO, and no detector is significantly better than another (Holm-corrected p = 1.00).
- **Label-dependent framing inflates the CWT model.** Çelik's framing places frames twice as densely inside annotated regions (5 ms instead of 10 ms hop), in the test set too. It gives F1 0.947; uniform 10 ms frames give 0.728.

Full tables: [`results/results_summary.md`](results/results_summary.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `bsbench/bsbench_core.py` | Data index, duplicate audit, split protocols, Ficek STFT front end, metrics and statistics (NumPy/pandas only) |
| `bsbench/bsbench_torch.py` | Çelik CWT features, HuBERT embeddings, the four detectors and their training loops |
| `bsbench/bsbench_analysis.py` | Çelik post-processing, evaluation of saved runs, summary tables |
| `notebooks/bowel_sound_benchmark.ipynb` | Colab notebook that runs the whole benchmark (125 runs) and writes the summary |
| `splits/splits.csv` | Every train/validation/test assignment used: protocol, k, seed, held-out set, role, clip |
| `splits/excluded_q_clips.csv` | The 119 q clips removed, each with its b duplicate and its original split |
| `splits/clip_index.csv` | All 1,606 clips with subject letter, official split and duplicate partner |
| `results/` | Summary tables, per-run metrics, per-subject LOSO F1, clinical agreement, audit results, and one JSON log per run |
| `scripts/make_splits.py` | Regenerates `splits/` from the dataset's `files.csv` |
| `scripts/make_figure1.py` | Draws Fig. 1 of the paper from `results/` |
| `figures/` | Fig. 1 as PDF (vector) and PNG |

The split files reproduce exactly the train, validation and test clips of all 125 runs in `results/runs/`. That folder holds each run's JSON log (training details); the per-run predictions (`.npz`), which the summary cell reads, are left out for size and are produced by running the notebook.

## Data

The dataset is not redistributed here. Download version 2 of the Kaggle dataset ([doi:10.34740/kaggle/dsv/2825527](https://doi.org/10.34740/kaggle/dsv/2825527), CC BY-NC 4.0): 1,606 WAV files, their label CSVs and `files.csv`, which holds the official train/test split. The letter at the end of each file name (for example `407_c.wav`) is the first letter of the subject code, as confirmed by the dataset authors.

## Running the benchmark

The notebook was run on Google Colab with a Tesla T4 GPU and PyTorch 2.14.1.

1. Put the dataset folder in Google Drive and open `notebooks/bowel_sound_benchmark.ipynb` in Colab.
2. In the settings cell, set `DATA_DIR` to the dataset folder and `OUT_DIR` to an output folder.
3. Run all cells. The notebook writes the three modules, builds the index and the duplicate audit, caches features, runs a short smoke test, then trains all planned runs.

Runs are resumable: each finished run is saved and skipped on restart, and the long batch-16 Çelik run checkpoints every 10 minutes. The full plan takes several Colab sessions; the batch-16 run alone took about 3.9 hours. Re-run the last cell at any time to rebuild the summary from the runs finished so far.

Detector notes:

- **CRNN and CDNN** (Ficek et al., 2021) are re-implemented from the paper (342,281 and 115,521 parameters). Each clip is standardised separately.
- **CWT-CNN** (Çelik, 2026) is ported from the author's released code (373,217 parameters with 28 + 22 wavelet scales). The main runs use 128 frames per batch with the learning rate and EMA decay rescaled; one run uses the original batch of 16.
- **HuBERT + head** uses frozen HuBERT-Base features averaged over its 12 transformer layers, with a small bidirectional GRU head.

After the runs, the code was changed in two ways that do not change results: training checkpoints for the Çelik model, and a fused, mathematically identical EMA update.

## Requirements

See `requirements.txt`. `bsbench_core.py` needs only NumPy and pandas; the rest needs PyTorch, torchaudio (or transformers for HuBERT) and PyWavelets.

## Citation

If you use this code or the split definitions, please cite the paper above and the dataset:

- J. Ficek, K. Radzikowski, J. K. Nowak, O. Yoshie, J. Walkowiak, and R. Nowak, "Analysis of gastrointestinal acoustic activity using deep neural networks," *Sensors*, vol. 21, no. 22, Art. no. 7602, 2021, doi:10.3390/s21227602.
- R. Nowak, J. Nowak, J. Ficek, and K. Radzikowski, "Bowel sounds" (version 2), Kaggle, 2021, doi:10.34740/kaggle/dsv/2825527.

To cite this code and the split definitions directly:

- S. Biswas, "Data leakage in bowel sound detection: a subject-independent benchmark (code, splits and results)," v1.0, Zenodo, 2026, doi:10.5281/zenodo.25120319.

A `CITATION.cff` file is included for GitHub and Zenodo.

## Licence

Code: MIT (see `LICENSE`). The dataset keeps its own licence (CC BY-NC 4.0).
