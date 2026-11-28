# Retrieval-FM: Personalised Stress Detection

Code for the paper:

> **Retrieval-Augmented Personalisation for Wearable Stress Detection using Frozen Foundation Models**
> https://dl.acm.org/doi/10.1145/3776591.3836729

Lightweight retrieval-augmented personalisation for wearable-based stress detection. Frozen foundation model embeddings (MOMENT, Chronos, HuBERT) are used to retrieve similar physiological patterns from a target user's history. Retrieved patterns are encoded into a personalisation embedding via a SetTransformer and combined with base representations in a CNN-Transformer encoder through FiLM modulation. No labelled user data required at inference.

## Setup

```bash
# with uv
uv sync

# or conda
conda env create -f environment.yml
conda activate <env>
```

## Usage

**Step 1 — precompute foundation model embeddings:**
```bash
python scripts/extract_embeddings.py --model moment  # or chronos / hubert
```

**Step 2 — run experiments:**
```bash
# Baseline (no personalisation)
python main.py

# Main method (FM retrieval + SetTransformer + FiLM)
python main_fm_set.py --model moment --emb_file embeddings/wesad_stress_moment.npz

# FM + SVM baseline
python scripts/moment_svm.py
```

## Datasets

- [WESAD](https://archive.ics.uci.edu/dataset/465/wesad) — wrist-worn physiological signals, stress/baseline labels. Preprocessed parquet: [LouisSimon/wesad-parquet](https://huggingface.co/datasets/LouisSimon/wesad-parquet).

### Using your own dataset

Only WESAD preprocessing (`load_wesad` in `load_dataset.py`) ships here. To add another wearable dataset (e.g. K-EmoCon), write your own loader that produces a parquet file shaped like WESAD's:

| column | type | description |
|---|---|---|
| `user` | str | subject / session ID |
| `stress` | int | window label (WESAD: 1/2/3) |
| `eda`, `bvp`, `temp`, `acc_x`, `acc_y`, `acc_z` | float32 array | signal slice for the window, at native sampling rate |
| `ctxt_eda`, `ctxt_bvp`, `ctxt_temp`, `ctxt_acc_x`, `ctxt_acc_y`, `ctxt_acc_z` | float32 array | pre-window history, decimated to 4 Hz and left-zero-padded to a fixed length |

One row per sliding window. See `load_wesad` for a reference implementation (windowing, context extraction, label voting).

## Citation

If you use this code, please cite:

```bibtex

@inproceedings{simon2026retrieval,
	title = {Retrieval-{Augmented} {Personalization} with {Foundation} {Models} for {Wearable} {Stress} {Detection}},
	doi = {10.1145/3776591.3836729},
	booktitle = {Companion {Publication} of the 28th {International} {Conference} on {Multimodal} {Interaction}},
	publisher = {Association for Computing Machinery},
	author = {Simon, Louis and Chetouani, Mohamed},
	month = oct,
	year = {2026},
	pages = {270--282},
}

```
