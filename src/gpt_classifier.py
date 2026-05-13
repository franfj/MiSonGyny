"""
MiSonGyny: GPT-5.4 prompt-based classifier (backup).
IberLEF 2026 — CodaBench: https://www.codabench.org/competitions/15010/

Subtask 1: Binary misogyny detection
Subtask 2: Fine-grained classification
Requires: OPENAI_API_KEY env var.
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI
from sklearn.metrics import f1_score, classification_report

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SUBTASK_LABELS = {
    1: ["Misogynistic", "Not Misogynistic"],
    2: ["Sexualisation", "Violence", "Hate", "Not Related"],
}

MODEL = "gpt-5.4"
MAX_COMPLETION_TOKENS = 64
TEMPERATURE = 0.0

SYSTEM_PROMPTS = {
    1: """\
You are an expert annotator for misogyny detection in song lyrics.
Given song lyrics (or an excerpt), classify the text as:
- Misogynistic: the text contains misogynistic content.
- Not Misogynistic: the text does not contain misogynistic content.

Respond with ONLY the label name, nothing else.""",

    2: """\
You are an expert annotator for fine-grained misogyny classification in song lyrics.
Given song lyrics (or an excerpt), classify the text into exactly ONE category:
- Sexualisation: the text objectifies or sexualises women.
- Violence: the text promotes or describes violence against women.
- Hate: the text expresses hatred or contempt toward women.
- Not Related: the text is not related to misogyny.

Respond with ONLY the label name, nothing else.""",
}

USER_TEMPLATE = "Lyrics:\n{text}\n\nLabel:"


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
class GPTMisonGynyClassifier:
    def __init__(self, subtask: int, model=MODEL, max_tokens=MAX_COMPLETION_TOKENS, temperature=TEMPERATURE):
        self.client = OpenAI()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.subtask = subtask
        self.labels = SUBTASK_LABELS[subtask]
        self.system_prompt = SYSTEM_PROMPTS[subtask]

    def classify_one(self, text: str, retries: int = 3) -> str:
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": USER_TEMPLATE.format(text=text[:3000])},
                    ],
                    max_completion_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                raw = response.choices[0].message.content.strip()
                for label in self.labels:
                    if label.lower() in raw.lower():
                        return label
                return raw
            except Exception as e:
                if attempt < retries - 1:
                    wait = 2 ** (attempt + 1)
                    print(f"  Retry {attempt+1}/{retries}: {e}. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  Failed after {retries} attempts: {e}")
                    return "UNKNOWN"

    def classify_batch(self, texts: list[str], verbose: bool = True) -> list[str]:
        predictions = []
        for i, text in enumerate(texts):
            pred = self.classify_one(text)
            predictions.append(pred)
            if verbose and (i + 1) % 10 == 0:
                print(f"  Classified {i+1}/{len(texts)}")
        return predictions


# ---------------------------------------------------------------------------
# Data helpers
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
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="MiSonGyny GPT-5.4 Classifier")
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--subtask", type=int, choices=[1, 2], required=True)
    parser.add_argument("--text_col", default="text")
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    assert os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY environment variable"

    df = load_data(args.input_path, text_col=args.text_col, label_col=args.label_col)
    classifier = GPTMisonGynyClassifier(subtask=args.subtask)

    print(f"Classifying {len(df)} samples (subtask {args.subtask}) with {MODEL}...")
    df["prediction"] = classifier.classify_batch(df["text"].tolist())

    out_path = args.output_path or f"predictions_misongyny_st{args.subtask}_gpt.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

    if args.evaluate and "label" in df.columns:
        labels = SUBTASK_LABELS[args.subtask]
        valid = df[df["prediction"].isin(labels)]
        print(f"\nValid predictions: {len(valid)}/{len(df)}")
        macro_f1 = f1_score(valid["label"], valid["prediction"], average="macro", labels=labels)
        print(f"Macro-F1: {macro_f1:.4f}")
        print(classification_report(valid["label"], valid["prediction"], labels=labels))


if __name__ == "__main__":
    main()
