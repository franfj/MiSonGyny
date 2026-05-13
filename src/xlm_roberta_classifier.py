"""
MiSonGyny: Misogyny Detection in Song Lyrics
Transformer-based classifier using XLM-RoBERTa.
IberLEF 2026 — CodaBench: https://www.codabench.org/competitions/15010/

Subtask 1: Binary misogyny detection (Misogynistic, Not Misogynistic)
Subtask 2: Fine-grained (Sexualisation, Violence, Hate, Not Related)
Metric: macro-F1
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------------
# Configuration — switch via --subtask flag
# ---------------------------------------------------------------------------
SUBTASK_LABELS = {
    1: ["Misogynistic", "Not Misogynistic"],
    2: ["Sexualisation", "Violence", "Hate", "Not Related"],
}

DEFAULT_MODEL = "xlm-roberta-base"
MAX_LENGTH = 512  # song lyrics can be longer
SEED = 42


def get_label_maps(subtask: int):
    labels = SUBTASK_LABELS[subtask]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}
    return labels, label2id, id2label


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SongLyricsDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt"
        )
        self.labels = labels

    def __len__(self):
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".csv":
        df = pd.read_csv(p)
    elif p.suffix in (".tsv", ".tab"):
        df = pd.read_csv(p, sep="\t")
    elif p.suffix in (".json", ".jsonl"):
        df = pd.read_json(p, lines=p.suffix == ".jsonl")
    else:
        df = pd.read_csv(p)
    if text_col != "text" and text_col in df.columns:
        df = df.rename(columns={text_col: "text"})
    if label_col != "label" and label_col in df.columns:
        df = df.rename(columns={label_col: "label"})
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"macro_f1": macro_f1}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    labels_list, label2id, id2label = get_label_maps(args.subtask)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    df = load_data(args.train_path, text_col=args.text_col, label_col=args.label_col)
    df["label_id"] = df["label"].map(label2id)
    assert df["label_id"].notna().all(), f"Unknown labels: {df[df['label_id'].isna()]['label'].unique()}"

    texts = df["text"].tolist()
    label_ids = df["label_id"].values

    if args.dev_path:
        dev_df = load_data(args.dev_path, text_col=args.text_col, label_col=args.label_col)
        dev_df["label_id"] = dev_df["label"].map(label2id)
        train_dataset = SongLyricsDataset(texts, label_ids, tokenizer, args.max_length)
        dev_dataset = SongLyricsDataset(
            dev_df["text"].tolist(), dev_df["label_id"].values, tokenizer, args.max_length
        )
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        train_idx, dev_idx = next(skf.split(texts, label_ids))
        train_dataset = SongLyricsDataset(
            [texts[i] for i in train_idx], label_ids[train_idx], tokenizer, args.max_length
        )
        dev_dataset = SongLyricsDataset(
            [texts[i] for i in dev_idx], label_ids[dev_idx], tokenizer, args.max_length
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels_list), id2label=id2label, label2id=label2id
    )

    output_dir = args.output_dir or f"./output_misongyny_st{args.subtask}_{Path(args.model_name).name}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    trainer.save_model(os.path.join(output_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(output_dir, "best_model"))

    results = trainer.evaluate()
    print(f"\n=== Dev Results (Subtask {args.subtask}) ===")
    print(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(args):
    _, _, id2label = get_label_maps(args.subtask)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()

    df = load_data(args.test_path, text_col=args.text_col)
    dataset = SongLyricsDataset(df["text"].tolist(), tokenizer=tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size * 2, shuffle=False)

    all_preds = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)

    df["prediction"] = [id2label[p] for p in all_preds]
    out_path = args.output_path or f"predictions_misongyny_st{args.subtask}.csv"
    df.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="MiSonGyny XLM-RoBERTa Classifier")
    sub = parser.add_subparsers(dest="command")

    tp = sub.add_parser("train")
    tp.add_argument("--train_path", required=True)
    tp.add_argument("--dev_path", default=None)
    tp.add_argument("--subtask", type=int, choices=[1, 2], required=True)
    tp.add_argument("--model_name", default=DEFAULT_MODEL)
    tp.add_argument("--max_length", type=int, default=MAX_LENGTH)
    tp.add_argument("--batch_size", type=int, default=8)
    tp.add_argument("--epochs", type=int, default=10)
    tp.add_argument("--lr", type=float, default=2e-5)
    tp.add_argument("--output_dir", default=None)
    tp.add_argument("--text_col", default="text")
    tp.add_argument("--label_col", default="label")

    pp = sub.add_parser("predict")
    pp.add_argument("--test_path", required=True)
    pp.add_argument("--model_path", required=True)
    pp.add_argument("--subtask", type=int, choices=[1, 2], required=True)
    pp.add_argument("--max_length", type=int, default=MAX_LENGTH)
    pp.add_argument("--batch_size", type=int, default=8)
    pp.add_argument("--output_path", default=None)
    pp.add_argument("--text_col", default="text")

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
