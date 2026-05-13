# MiSonGyny @ IberLEF 2026

Source code, predictions and the reproduction recipe for the
**OpenCódice** submission to the
[MiSonGyny 2026](https://www.codabench.org/competitions/15010/) shared
task at IberLEF 2026.

The task asks systems to analyse Spanish-language song lyrics along three
orthogonal axes:

- **Subtask 1**: binary misogyny classification (M / NM)
- **Subtask 2**: multi-label classification of misogyny subtype on the
  misogynistic subset, with three independent binary heads —
  sexualisation (S), violence (V), hate speech (H)
- **Subtask 3**: binary detection of gender stereotype (Y / N)

All three subtasks are scored with macro-F1.

## Submitted system

A fold-aware ensemble of two multilingual / Spanish encoders with
subtask-specific heads:

1. **XLM-RoBERTa-base** (`src/xlm_roberta_classifier.py`) — the multilingual
   default backbone, fine-tuned per subtask with five-fold stratified
   cross-validation, class-weighted cross-entropy on the binary subtasks,
   and three independent binary cross-entropy heads on Subtask 2.
2. **BERTIN-RoBERTa-Spanish** (`src/train_v3_ensemble.py`) — the
   monolingual Spanish ablation, which beats XLM-R-base by roughly
   0.01–0.02 macro-F1 across all three subtasks under the same training
   recipe and was used for the final per-subtask submissions.

Per-head threshold tuning is applied on Subtask 2 from a constrained grid
`{0.30, 0.35, 0.40, 0.45, 0.50}` chosen to avoid over-fitting the small
development partition. The final per-head thresholds are
`τ_S = 0.45`, `τ_V = 0.35`, `τ_H = 0.40`.

The submitted system scored **0.8448**, **0.6645** and **0.8039**
macro-F1 on Subtasks 1, 2 and 3, ranking **7th of 19 participating
teams** on the official leaderboard.

## Why no GPT-5.4 in the final submission

The campaign's initial plan was to use GPT-5.4 as the primary classifier
across all three subtasks. Every prompt variant we tried — zero-shot,
five-example few-shot, chain-of-thought, and an academic-researcher
framing in Spanish — returned majority-class predictions on the misogyny
labels, scoring exactly at the majority baseline of 0.41 macro-F1 on
Subtask 1 and at 0.16 macro-F1 on Subtask 2. The model's RLHF-trained
refusal behaviour treated the task as generation of a harmful judgment
about creative work and produced the safest possible output. We pivoted
the entire campaign to fine-tuning of open-weight encoders. The four
prompt variants are preserved in `src/gpt_classifier.py` and
`src/gpt_academic.py`, and their prediction files are in `results/` so
the refusal pattern can be verified directly.

## Repository layout

```
src/                          Training, inference and analysis scripts
release/
  task_1_predictions.csv      Final Subtask 1 predictions (M / NM)
  task_2_predictions.csv      Final Subtask 2 predictions (S, V, H columns)
  task_3_predictions.csv      Final Subtask 3 predictions (Y / N)
  submission.zip              Zip uploaded to CodaBench
results/
  task1_gpt_zeroshot.csv      GPT-5.4 zero-shot predictions (failed)
  task1_gpt_fewshot.csv       GPT-5.4 few-shot predictions (failed)
  task1_gpt_cot.csv           GPT-5.4 chain-of-thought (failed)
  task1_gpt_academic.csv      GPT-5.4 academic framing (failed)
  task2_gpt_*.csv             GPT-5.4 Subtask 2 predictions (failed)
  task3_gpt_academic.csv      GPT-5.4 academic framing on stereotype
  gpt_scores.json             Macro-F1 scores for the GPT variants
RECIPE.md                     Step-by-step reproduction recipe
requirements.txt              Python dependencies
LICENSE                       MIT
```

## Quick reproduction

```bash
pip install -r requirements.txt

# Fine-tune XLM-RoBERTa-base on Subtask 1
python src/xlm_roberta_classifier.py --subtask 1 --train data/train.csv

# Fine-tune the ensemble (XLM-R + BERTIN) per subtask
python src/train_v3_ensemble.py

# Scrape missing test lyrics (78.5% → 100% coverage)
python src/scrape_lyrics.py

# Optionally reproduce the failed GPT-5.4 baselines
export OPENAI_API_KEY=...
python src/gpt_classifier.py --subtask 1 --split test
python src/gpt_academic.py
```

See [`RECIPE.md`](RECIPE.md) for the complete cookbook including data
preparation, environment variables, GPU notes, threshold tuning and
expected wall-clock times.

The training set, development set and test set are not included in this
repository (they belong to the task organisers). The CodaBench
competition page is the authoritative source.

## System description paper

The methodology and the full set of strategies explored during the
campaign are documented in the system description paper, published at
the IberLEF 2026 working notes on CEUR-WS.

```bibtex
@inproceedings{rodrigogines2026misongyny,
  author    = {Rodrigo-Gin{\'e}s, Francisco-Javier and Chamorro-Padial, Jorge},
  title     = {{OpenC{\'o}dice at MiSonGyny 2026: Multilingual Fine-Tuning
               for Misogyny, Subtype and Stereotype Detection in Spanish
               Song Lyrics after a Content-Safety Pivot}},
  booktitle = {Proceedings of the Iberian Languages Evaluation Forum
               (IberLEF 2026), co-located with SEPLN 2026, CEUR-WS.org},
  year      = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
