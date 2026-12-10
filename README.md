# Reproducing AHA-Memes: Text, Image and Late-Fusion Baselines (Task A1)

A three-seed reproduction of the binary hate-detection baselines (Task A1) from
[AHA-Memes: A Fine-Grained Multimodal Benchmark for Hate Detection in Arabic Memes](https://aclanthology.org/2026.arabicnlp-main.27/)
(Kmainasi et al., ArabicNLP 2026), with paired significance tests and an error analysis that go beyond the paper.

**Authors:** Ruba Alharbi and Gharam Alotaibi. Advanced Deep Learning course project, Department of Computer Science and Artificial Intelligence, Umm Al-Qura University, December 2026.

## Main findings

- **RQ1, reproduction.** All four models reproduce the published Macro-F1 within ±0.01 on a single Colab T4 GPU, and the ranking is the same (fusion > text > image).
- **RQ2, significance.** Late fusion's Macro-F1 gain over text-only (+0.011) is not statistically significant (95% CI [−0.007, +0.030]; McNemar p = 0.75 / 0.19 / 0.33). Its gain in hateful recall (+0.092, CI [+0.061, +0.125]) is significant.
- **RQ3, where fusion helps.** The image helps most on short-text memes: hateful recall rises from 0.39 to 0.52 on the shortest OCR-length quartile. The cost is more false alarms: fusion misses 31 fewer hateful memes but raises 34 more false positives.

## Results (test set, mean ± std over seeds 42/43/44)

| Model | Macro-F1 (ours) | Macro-F1 (paper) | Accuracy | Hateful recall |
|---|---|---|---|---|
| Majority baseline | 0.399 | 0.399 | 0.663 | 0.000 |
| Text: MARBERTv2 | 0.718 ± 0.013 | 0.709 | 0.760 ± 0.009 | 0.555 ± 0.033 |
| Image: ConvNeXt-V2-Tiny | 0.652 ± 0.019 | 0.657 | 0.702 ± 0.012 | 0.483 ± 0.043 |
| Image: BEiT-base | 0.653 ± 0.002 | 0.651 | 0.701 ± 0.005 | 0.490 ± 0.012 |
| Fusion: MARBERTv2 + BEiT | **0.729 ± 0.005** | 0.724 | 0.757 ± 0.007 | **0.647 ± 0.017** |

Per-seed results, significance tests and the OCR-length breakdown are in [`results/`](results/).

## Repository layout

```
notebooks/   Colab notebooks, in run order (outputs removed, see "Data and ethics")
patches/     fix_layernorm_reload.py: the checkpoint-reload fix for the text model
results/     result tables (CSV): main, per seed, significance, OCR length
figures/     figures used in the report and slides
scripts/     strip_notebooks.py: removes notebook outputs before publishing
```

| Notebook | What it does | Ran by |
|---|---|---|
| `01_text_setup_and_unfixed_runs` | Setup, Majority baseline, MARBERTv2 runs without the fix | Ruba |
| `02_text_fixed_runs` | MARBERTv2, three seeds, with the LayerNorm fix | Ruba |
| `03_text_error_analysis` | Text-only error analysis (fixed runs) | Ruba |
| `04_image_runs` | ConvNeXt-V2-Tiny and BEiT-base, three seeds each | Ruba |
| `05_fusion_runs` | MARBERTv2 + BEiT late fusion, three seeds | Gharam |
| `06_fusion_error_analysis` | Fusion error analysis | Gharam |
| `07_comparison_and_significance` | Final comparison, McNemar and paired bootstrap | Gharam |
| `08_figures` | Figures for the report and slides | Ruba |

## How to reproduce

All runs use the authors' official code and their dev-selected hyperparameters (`configs/selected.json`).

1. Open the notebooks in Google Colab with a **T4 GPU** runtime.
2. Each notebook clones the [official repository](https://github.com/MohamedBayan/AHA-Memes), installs it, and pins Transformers:
   ```bash
   pip install -e . && pip install -r requirements-train.txt
   pip install "transformers>=5.5,<5.6"
   ```
3. Download the data with `python -m aha.download` (train/dev/test, about 1.3 GB).
4. For the text model, apply the checkpoint fix once: `python patches/fix_layernorm_reload.py` (from the official repo root).
5. Run the notebooks in order. Each model is trained with seeds 42, 43 and 44; the best epoch is chosen on dev Macro-F1 and the test set is scored once.

| Model | LR | Head LR | Epochs | Batch |
|---|---|---|---|---|
| MARBERTv2 | 3e-5 | – | 10 | 32 |
| ConvNeXt-V2-Tiny | 5e-5 | – | 15 | 32 |
| BEiT-base | 5e-5 | – | 15 | 32 |
| MARBERTv2 + BEiT | 2e-5 | 1e-4 | 5 | 16 |

Shared settings: AdamW, weight decay 0.01, linear schedule with 6% warmup, max length 128 tokens, cross-entropy loss, threshold 0.5. No class weights, no data augmentation. One MARBERTv2 run takes about 15 minutes on a T4.

## Reproducibility notes

1. **Library version.** A fresh install pulls a Transformers version newer than 5.5, and the official scripts then fail because `TrainingArguments` no longer accepts `warmup_ratio`. Pinning `transformers>=5.5,<5.6` fixes it without touching the code.
2. **Silent checkpoint bug (text model).** Transformers 5.5 saves MARBERTv2's LayerNorm weights under legacy names (`gamma`/`beta`). The Trainer's `load_best_model_at_end` then restores every weight of the best epoch except LayerNorm, which keeps its last-epoch values. [`patches/fix_layernorm_reload.py`](patches/fix_layernorm_reload.py) reloads the best checkpoint with `from_pretrained`. Effect: Macro-F1 0.710 ± 0.022 → 0.718 ± 0.013, smaller than the seed variance. The fusion script keeps its best epoch in memory, and for all six image runs the final dev score equals the best recorded dev score, so neither is affected.
3. **GPU nondeterminism.** Two text runs with identical settings and seed 42 gave test Macro-F1 of 0.724 and 0.712. Single-run differences of about 0.01 between models should not be read as a clear win.
4. **Documentation mismatch.** The official README's example command trains fusion for 10 epochs; `selected.json`, which the run script reads, uses 5. We followed `selected.json`.

## Data and ethics

- The AHA-Memes dataset ([QCRI/AHA-MEMES](https://huggingface.co/datasets/QCRI/AHA-MEMES)) is licensed **CC BY-NC 4.0** and contains offensive and hateful content, including names and social-media handles. **No data, images or meme text are included in this repository.** Notebook outputs were removed with `scripts/strip_notebooks.py` for the same reason.
- Dialect labels used in the analysis are model-generated metadata (Gemini 3.1 Pro), not human annotations, so the dialect analysis is exploratory.
- Hate-detection models make errors in both directions and should support human moderators rather than replace them.

## Citation

If you use this reproduction, please cite the original paper:

```bibtex
@inproceedings{kmainasi2026ahamemes,
  title     = {{AHA}-Memes: A Fine-Grained Multimodal Benchmark for Hate Detection in Arabic Memes},
  author    = {Kmainasi, Mohamed Bayan and Shahroor, Ali Ezzat and Hasnat, Abul and Biswas, Md. Rafiul and Zaghouani, Wajdi and Alam, Firoj},
  booktitle = {Proceedings of the Fourth Arabic Natural Language Processing Conference (ArabicNLP 2026)},
  pages     = {384--408},
  year      = {2026}
}
```

## Acknowledgements

This work builds entirely on the authors' [official code](https://github.com/MohamedBayan/AHA-Memes) and data.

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
