# Task 1 — Mountain Name Recognition (NER)

Fine-tuned BERT token-classification model that identifies mountain names in
free text. Entity scheme: **BIO** (`O`, `B-MOUNTAIN`, `I-MOUNTAIN`).

## Project structure

```
mountain-ner/
├── data/                      # generated dataset (jsonl + CoNLL + stats)
├── notebooks/
│   ├── dataset_creation.ipynb # how & why the dataset was built
│   └── demo.ipynb             # inference demo with visualization
├── src/
│   ├── generate_dataset.py    # dataset generation (templates + gazetteer)
│   ├── train.py               # fine-tuning script (HF Trainer)
│   └── inference.py           # CLI + library for extraction
├── requirements.txt
└── README.md
```

File responsibilities: `generate_dataset.py` — template+gazetteer generation,
BIO labeling, hard negatives, entity-aware split, JSONL+CoNLL export;
`train.py` — subword label alignment (first-subword strategy, `-100`
masking), entity-level seqeval metrics, early stopping, best-checkpoint
restore, final test report; `inference.py` — `MountainNER` class + CLI with
confidence scores and character spans, `aggregation_strategy="first"`
mirroring the training-time alignment.

## Setup & usage

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. (Re)generate the dataset — deterministic with the fixed seed
python src/generate_dataset.py --n_positive 1800 --n_negative 600 --out_dir data

# 2. Train
python src/train.py --model_name bert-base-cased --data_dir data \
    --output_dir models/mountain-ner-bert --epochs 4

# 3. Inference
python src/inference.py --model models/mountain-ner-bert/final \
    --text "We hiked from Chamonix to the base of Mont Blanc."
# -> We hiked from Chamonix to the base of [[Mont Blanc]].

# 4. Demo
jupyter notebook notebooks/demo.ipynb
```

> **Model weights:** https://huggingface.co/Empt1ne77/mountain-ner-bert
> Or you can download "models" folder on GitHub

## Solution details

**Dataset.** No public "mountain NER" dataset exists, so it is generated:
~110 real mountain names (single- and multi-word) inserted into ~35 varied
sentence templates, plus **hard negatives** — sentences with "mount"
(verb), "peak" (metaphor), "a mountain of paperwork", "Everest Insurance"
(org), "Mr. Fuji" (person) — so the model learns that context, not the
word itself, defines the entity. The split is **entity-aware**: ~10
mountain names appear only in val/test, so metrics measure generalization
to unseen entities rather than memorization of the gazetteer. Tokenization
of templates and gazetteer entries is identical, so exact-match labeling
cannot silently miss entities. Full rationale and statistics:
`notebooks/dataset_creation.ipynb`.

**Training.** Backbone `bert-base-cased` (casing matters for NER;
`dslim/bert-base-NER` is a drop-in alternative via `--model_name`).
Subword alignment: the first subword of each word carries the label, the
rest get `-100` (ignored by the loss). Evaluation is **entity-level span
F1 via seqeval** — token accuracy is intentionally not reported: with ~90%
`O` tokens an all-`O` model scores ~90% while being useless. Best-on-val
checkpoint is restored and evaluated on the held-out test split; expected
F1 is typically 0.90–0.97 (report your actual `classification_report`).
