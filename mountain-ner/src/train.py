"""
Usage:
    python src/train.py \
        --model_name bert-base-cased \
        --data_dir data \
        --output_dir models/mountain-ner-bert \
        --epochs 4 --batch_size 16 --lr 3e-5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

LABELS = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_dataset(data_dir: str) -> DatasetDict:
    splits = {}
    for name in ["train", "val", "test"]:
        records = load_jsonl(Path(data_dir) / f"{name}.jsonl")
        splits[name] = Dataset.from_dict(
            {
                "tokens": [r["tokens"] for r in records],
                "ner_tags": [[LABEL2ID[t] for t in r["ner_tags"]] for r in records],
            }
        )
    return DatasetDict(splits)


def make_tokenize_and_align(tokenizer, label_all_subwords: bool = False):
    """Returns a mapping function that tokenizes words into subwords and
    aligns word-level labels to subword-level labels (see module docstring)."""

    def tokenize_and_align(examples):
        tokenized = tokenizer(
            examples["tokens"],
            truncation=True,
            max_length=128,
            is_split_into_words=True,  # crucial: input is pre-tokenized words
        )
        all_labels = []
        for i, word_labels in enumerate(examples["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=i)
            labels, prev_word = [], None
            for word_id in word_ids:
                if word_id is None:                # [CLS]/[SEP]/pad
                    labels.append(-100)
                elif word_id != prev_word:         # first subword of a word
                    labels.append(word_labels[word_id])
                else:                              # continuation subword
                    if label_all_subwords:
                        # Convert B- to I- for continuations to keep BIO valid
                        lab = word_labels[word_id]
                        lab = LABEL2ID["I-MOUNTAIN"] if lab != LABEL2ID["O"] else lab
                        labels.append(lab)
                    else:
                        labels.append(-100)
                prev_word = word_id
            all_labels.append(labels)
        tokenized["labels"] = all_labels
        return tokenized

    return tokenize_and_align


def compute_metrics(eval_pred):
    """Entity-level (span) precision/recall/F1 via seqeval — the standard
    NER metric. Predictions on ignored positions (-100) are dropped."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    true_seqs, pred_seqs = [], []
    for pred_row, label_row in zip(preds, labels):
        true_seq, pred_seq = [], []
        for p, l in zip(pred_row, label_row):
            if l == -100:
                continue
            true_seq.append(ID2LABEL[l])
            pred_seq.append(ID2LABEL[p])
        true_seqs.append(true_seq)
        pred_seqs.append(pred_seq)

    return {
        "precision": precision_score(true_seqs, pred_seqs),
        "recall": recall_score(true_seqs, pred_seqs),
        "f1": f1_score(true_seqs, pred_seqs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="bert-base-cased",
                    help="Any HF token-classification backbone. "
                         "Cased models matter for NER: 'Everest' vs 'everest'.")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default="models/mountain-ner-bert")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    ds = build_dataset(args.data_dir)
    tokenized = ds.map(
        make_tokenize_and_align(tokenizer),
        batched=True,
        remove_columns=ds["train"].column_names,
    )
    
    collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,       # restore best val-F1 checkpoint
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=25,
        report_to="none",
        fp16=torch.cuda.is_available(),    # mixed precision on GPU
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["val"],
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    print("\n===== TEST SET (contains mountain names never seen in training) =====")
    test_out = trainer.predict(tokenized["test"])
    logits, labels = test_out.predictions, test_out.label_ids
    preds = np.argmax(logits, axis=-1)
    true_seqs, pred_seqs = [], []
    for pred_row, label_row in zip(preds, labels):
        t, p = [], []
        for pi, li in zip(pred_row, label_row):
            if li == -100:
                continue
            t.append(ID2LABEL[li])
            p.append(ID2LABEL[pi])
        true_seqs.append(t)
        pred_seqs.append(p)
    print(classification_report(true_seqs, pred_seqs, digits=4))

    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Model saved to {final_dir}")


if __name__ == "__main__":
    main()
