# AHA-Memes Task A1 Reproduction

This repository contains our reproduction materials for Task A1 of **AHA-Memes: A Fine-Grained Multimodal Benchmark for Hate Detection in Arabic Memes**.

The current scope is the binary hateful-meme classification task. The repository is intended to make the analysis and publication figures reproducible without distributing the gated dataset.

## Repository contents

```text
.
├── notebooks/
│   ├── AHA-Memes_01_Setup_TextOnly_v2.ipynb
│   ├── AHA-Memes_02_TextOnly_Fixed.ipynb
│   ├── AHA_Memes_03_TextOnly_ErrorAnalysis_v2.ipynb
│   ├── AHA-Memes_04_Image_Fusion.ipynb
│   ├── AHA-Memes_04_Fusion_ErrorAnalysis.ipynb
│   ├── AHA-Memes_05_Final_Comparison.ipynb
│   └── AHA_Memes_06_Publication_Figures.ipynb
├── scripts/
│   ├── AHA_Memes_06_Publication_Figures.py
│   ├── build_colab_notebook.py
│   └── build_report.py
├── results/
│   └── figures/
├── docs/
│   ├── reproduce.md
│   └── reproduction_scope.md
├── requirements.txt
└── requirements-train.txt
```

The notebooks cover setup, text-only training, text error analysis, image/fusion training, fusion error analysis, final comparison, and publication figures. Their names preserve the organization used in the shared project folder.

The selected training commands are documented in [`docs/reproduce.md`](docs/reproduce.md). The training notebooks should be added only after exporting the notebooks that were actually used for the three experiments.

## Experimental scope

- Dataset: AHA-Memes, Task A1
- Split: 3,500 train / 500 dev / 1,000 test
- Metric: Macro-F1, with accuracy and hateful-class recall reported as secondary metrics
- Text encoder: `UBC-NLP/MARBERTv2`
- Image encoders: `facebook/convnextv2-tiny-22k-224` and `microsoft/beit-base-patch16-224`
- Multimodal model: late fusion of MARBERTv2 and BEiT representations
- Evaluation: three random seeds; best epoch selected using dev Macro-F1
- Hardware: one NVIDIA T4 GPU

## Reproducibility and data access

The dataset and raw meme images are **not included** in this repository. They remain subject to the original dataset access conditions. Obtain access through the official AHA-Memes/Hugging Face instructions, then configure the required Hugging Face authentication locally.

Do not commit access tokens, `.env` files, raw images, downloaded datasets, model checkpoints, or prediction dumps containing sensitive data.

## Installation

For analysis and figures:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For fine-tuning, install a PyTorch build compatible with the available CUDA version, then run:

```bash
pip install -r requirements-train.txt
```

## Running the figures notebook

Open `notebooks/AHA_Memes_06_Publication_Figures.ipynb` in Google Colab or Jupyter. Update the paths to the locally available result tables and prediction files, then run all cells. The same code is available as `scripts/AHA_Memes_06_Publication_Figures.py`.

## Important interpretation note

The reproduction supports close agreement with the published Task A1 results. A small Macro-F1 difference between text-only and fusion models should not be described as a statistically significant overall improvement unless the corresponding paired test or confidence interval supports that claim. Exploratory OCR-length and dialect analyses should be labelled as exploratory.

## Citation

Please cite the original AHA-Memes paper and dataset when using the benchmark or this reproduction.
