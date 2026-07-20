"""
inference.py
============
Loads the fine-tuned mountain-NER model and extracts mountain names from
raw text (no pre-tokenization required from the user).

Two usage modes:
  1. CLI:      python src/inference.py --model models/mountain-ner-bert/final \
                   --text "We hiked from Chamonix to the base of Mont Blanc."
  2. Library:  from inference import MountainNER
               ner = MountainNER("models/mountain-ner-bert/final")
               ner.extract("...")

Implementation notes (why not just pipeline(...)?):
We use HF's `pipeline` with aggregation_strategy="first". This groups
subword predictions back into whole-word entities and resolves label
conflicts inside a word by taking the FIRST subword's label — mirroring
exactly how we trained. Using a
mismatched aggregation strategy vs. training-time alignment is a classic
source of degraded inference quality.
"""

import argparse
import json

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline


class MountainNER:
    def __init__(self, model_path: str, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.pipe = pipeline(
            task="token-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="first",
            device=0 if device == "cuda" else -1,
        )

    def extract(self, text: str, threshold: float = 0.5):
        """Returns a list of found mountains:
        [{"name": str, "score": float, "start": int, "end": int}, ...]
        start/end are character offsets into the original text."""
        raw = self.pipe(text)
        results = []
        for ent in raw:
            if ent["entity_group"] != "MOUNTAIN":
                continue
            if ent["score"] < threshold:
                continue
            results.append(
                {
                    "name": text[ent["start"]:ent["end"]],
                    "score": round(float(ent["score"]), 4),
                    "start": int(ent["start"]),
                    "end": int(ent["end"]),
                }
            )
        return results

    def highlight(self, text: str, threshold: float = 0.5) -> str:
        """Returns the text with mountains wrapped in [[...]] — handy for
        quick terminal demos."""
        ents = self.extract(text, threshold)
        out, last = [], 0
        for e in ents: 
            out.append(text[last:e["start"]])
            out.append(f"[[{text[e['start']:e['end']]}]]")
            last = e["end"]
        out.append(text[last:])
        return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path or HF hub id of the fine-tuned model")
    ap.add_argument("--text", default=None, help="Text to analyze")
    ap.add_argument("--file", default=None, help="Path to a .txt file to analyze")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not args.text and not args.file:
        ap.error("Provide --text or --file")
    text = args.text or open(args.file, encoding="utf-8").read()

    ner = MountainNER(args.model)
    entities = ner.extract(text, args.threshold)

    print(ner.highlight(text, args.threshold))
    print(json.dumps(entities, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
