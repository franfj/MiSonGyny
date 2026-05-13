# Reproduction recipe

Step-by-step guide to reproduce the OpenCódice submission to
MiSonGyny 2026 from scratch.

## 0. Prerequisites

* Python 3.10+
* A CUDA-capable GPU with at least 16 GB of VRAM (we used a single
  RTX A6000 on a rented GPU instance). CPU-only inference is feasible
  but training XLM-RoBERTa-base on a 2 303-song dataset at
  `max_length=512` requires a GPU.
* Optional: `OPENAI_API_KEY` exported in the environment for the
  failed GPT-5.4 baselines.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

Major dependencies: `torch>=2.0`, `transformers>=4.40`, `lightgbm`,
`openai>=1.0`, `pandas`, `scikit-learn`, `tqdm`.

## 2. Place the official data

The dataset must be obtained from the task organisers via CodaBench.
Place the files as follows:

```
data/
  train_pahse_misongyny_26.csv     [sic; organiser-provided filename]
  Task 1 - Misogyny Speech Detection/
    TEST_Task_1.csv
  Task 2 - Fine-grained Misogyny Speech Detection/
    TEST_Task_2.csv
  Labels/
    TEST_LABELS_Task_1.csv         [if available]
    TEST_LABELS_Task_2.csv         [if available]
```

The training CSV has columns `song_title`, `song_artist`, `lyrics`,
`is_misogynistic` (M/NM), `type_sexualization`, `type_violence`,
`type_hate` (binary 0/1), and `has_gender_stereotype` (Y/N). The test
CSVs ship only `song_title`, `song_artist` and (for some rows)
`lyrics`.

## 3. Recover missing lyrics

The public test partition ships lyrics for only 78.5% of rows. The
multi-source scraper in `src/scrape_lyrics.py` recovers the remaining
124 / 576 by querying `lyrics.ovh`, `letras.com` and Genius in
succession, with a fuzzy artist/title match fallback and a length
sanity check.

```bash
python src/scrape_lyrics.py
```

Output: `data/test_with_lyrics.csv` (100% lyric coverage). Without
this step, predictions on songs with missing lyrics are forced to the
majority class and the test score drops by roughly 0.10 macro-F1.

## 4. Fine-tune the submitted system

The submitted system fine-tunes two encoders per subtask, then
averages their per-fold softmax outputs (Subtask 1, Subtask 3) or
their per-head sigmoid outputs (Subtask 2).

### 4.1 XLM-RoBERTa-base per subtask

```bash
python src/xlm_roberta_classifier.py --subtask 1 --train data/train_pahse_misongyny_26.csv
python src/xlm_roberta_classifier.py --subtask 2 --train data/train_pahse_misongyny_26.csv
python src/xlm_roberta_classifier.py --subtask 3 --train data/train_pahse_misongyny_26.csv
```

Each invocation runs five-fold stratified cross-validation,
saves per-fold checkpoints under `experiments/xlmr_subtask_{i}/`, and
emits per-fold prediction CSVs under `results/`.

Hyperparameters: `max_length=512`, `batch_size=16`,
`learning_rate=2e-5`, `epochs=10` with early stopping (`patience=3`),
warmup ratio `0.1`, weight decay `0.01`, seed `42`.

Wall-clock: roughly 25 minutes per subtask per fold on an A6000.

### 4.2 BERTIN-RoBERTa-Spanish per subtask (ensemble member)

```bash
python src/train_v3_ensemble.py
```

Same recipe as the XLM-R run, with the backbone swapped to
`bertin-project/bertin-roberta-base-spanish`. The script also handles
the per-head threshold tuning on Subtask 2 from the constrained grid
`{0.30, 0.35, 0.40, 0.45, 0.50}`.

### 4.3 Fold-aware ensembling

The submitted prediction files are produced by:

- Subtask 1: per-fold softmax averaged across five folds, BERTIN only.
- Subtask 2: per-head sigmoid averaged across five folds, unweighted
  XLM-R + BERTIN ensemble, then per-head threshold tuning.
- Subtask 3: per-fold softmax averaged across five folds, BERTIN only.

The ensembling code is in `src/train_v3_ensemble.py`.

## 5. Reproduce the failed GPT-5.4 baselines (optional)

The campaign's initial plan was to ground every subtask in GPT-5.4
prompting; every variant scored at the majority-class baseline on the
misogyny labels. To reproduce the failure:

```bash
export OPENAI_API_KEY=...
python src/gpt_classifier.py --subtask 1 --split test
python src/gpt_classifier.py --subtask 2 --split test
python src/gpt_academic.py
```

Expected scores: 0.4099 (Subtask 1 zero-shot / few-shot / CoT), 0.4118
(Subtask 1 academic framing), 0.1553 (Subtask 2 zero-shot). These are
saved to `results/gpt_scores.json`.

## 6. Submission file format

The CodaBench scorer expects a ZIP with three CSV files at the
top level:

```
submission.zip
├── task_1_predictions.csv   (columns: id, preds with values M or NM)
├── task_2_predictions.csv   (columns: id, S, V, H — three binary columns)
└── task_3_predictions.csv   (columns: id, preds with values Y or N)
```

The CSV files corresponding to our final submission are in `release/`.

## 7. Notes on reproducibility

* The XLM-R / BERTIN training is seeded but cross-hardware
  reproducibility is not guaranteed: CUDA non-determinism in
  `scatter_add_` can produce per-fold score differences in the fourth
  decimal.
* The GPT-5.4 calls use `temperature=0`. The refusal pattern is
  reproducible across model versions in our experience, but we cannot
  guarantee identical token-level outputs as the model is updated.
* The submitted `task_*_predictions.csv` files in `release/` are the
  exact files we uploaded to CodaBench. Comparing a freshly reproduced
  output against them is the cleanest end-to-end check.
