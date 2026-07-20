"""
generate_dataset.py
===================
Generates a synthetic, labeled dataset for Named Entity Recognition (NER)
of mountain names using template-based generation.

Why synthetic generation?
-------------------------
There is no large public "mountain NER" dataset. The standard practical
approach (also recommended in the task: "Look into possibilities of ChatGPT
for dataset generation") is to generate sentences programmatically or with
an LLM, inserting known mountain names into diverse sentence templates.

Labeling scheme: BIO (a.k.a. IOB2)
----------------------------------
    B-MOUNTAIN : first token of a mountain name
    I-MOUNTAIN : subsequent tokens of the same mountain name
    O          : any other token

Example:
    "We climbed Mont Blanc last summer"
     O    O      B-MOUNTAIN I-MOUNTAIN O   O

Output format: JSON lines + CoNLL, split into train/val/test.
Each JSON record: {"tokens": [...], "ner_tags": [...]}

Usage:
    python src/generate_dataset.py --n_positive 1800 --n_negative 600 --out_dir data
"""

import argparse
import json
import random
import re
from pathlib import Path

# --------------------------------------------------------------------------
# 1. Entity gazetteer: real mountain names (single- and multi-word).
#    Multi-word names are essential so the model learns I-MOUNTAIN tags.
# --------------------------------------------------------------------------
MOUNTAINS = [
    # Himalayas / Karakoram
    "Everest", "Mount Everest", "K2", "Kangchenjunga", "Lhotse", "Makalu",
    "Cho Oyu", "Dhaulagiri", "Manaslu", "Nanga Parbat", "Annapurna",
    "Gasherbrum I", "Broad Peak", "Shishapangma", "Ama Dablam",
    # Seven Summits & famous peaks
    "Kilimanjaro", "Mount Kilimanjaro", "Denali", "Mount Elbrus", "Elbrus",
    "Aconcagua", "Vinson Massif", "Puncak Jaya", "Mount Kosciuszko",
    # Alps
    "Mont Blanc", "Matterhorn", "Monte Rosa", "Eiger", "Jungfrau",
    "Grossglockner", "Zugspitze", "Dom", "Weisshorn", "Piz Bernina",
    "Gran Paradiso", "Dufourspitze",
    # North America
    "Mount Rainier", "Mount Whitney", "Mount Shasta", "Pikes Peak",
    "Mount Hood", "Mount St. Helens", "Grand Teton", "Mount Mitchell",
    "Mount Washington", "Longs Peak", "Mauna Kea", "Mauna Loa",
    "Mount Logan", "Popocatepetl", "Iztaccihuatl", "Orizaba",
    # South America
    "Ojos del Salado", "Huascaran", "Chimborazo", "Cotopaxi", "Illimani",
    "Fitz Roy", "Cerro Torre", "Alpamayo",
    # Europe (non-Alps)
    "Ben Nevis", "Snowdon", "Scafell Pike", "Mulhacen", "Aneto",
    "Mount Olympus", "Musala", "Gerlachovsky stit", "Triglav", "Rysy",
    "Hoverla", "Mount Ararat", "Kazbek", "Dykh-Tau",
    # Asia (other)
    "Mount Fuji", "Fuji", "Yu Shan", "Hallasan", "Mount Kinabalu",
    "Khan Tengri", "Pik Pobedy", "Ismoil Somoni Peak", "Damavand",
    "Mount Damavand", "Belukha",
    # Africa
    "Mount Kenya", "Ras Dashen", "Mount Meru", "Toubkal", "Mount Stanley",
    # Oceania / Antarctica
    "Aoraki", "Mount Cook", "Mount Taranaki", "Mount Erebus",
    # Ranges often referred to as peaks in text
    "Table Mountain", "Half Dome", "El Capitan", "Mount Baldy",
    "Mount Marcy", "Clingmans Dome", "Mount Katahdin",
]

# --------------------------------------------------------------------------
# 2. Sentence templates. {m} is replaced by a mountain name.
#    Varied registers: travel blogs, news, encyclopedic, casual chat.
# --------------------------------------------------------------------------
POSITIVE_TEMPLATES = [
    "Last summer we finally climbed {m} after two years of preparation.",
    "The view from the summit of {m} was absolutely breathtaking.",
    "{m} is one of the most dangerous peaks for inexperienced climbers.",
    "Our expedition to {m} was delayed by heavy snowfall.",
    "She dreams of standing on top of {m} one day.",
    "The north face of {m} has claimed many lives over the decades.",
    "Hikers usually reach the base camp of {m} in about five days.",
    "In 1953, the first successful ascent of {m} made headlines worldwide.",
    "The glaciers on {m} are retreating due to climate change.",
    "From our hotel window we could see {m} covered in fresh snow.",
    "Local guides know every trail on {m} by heart.",
    "The weather on {m} can change dramatically within minutes.",
    "{m} attracts thousands of tourists every single year.",
    "A new route to the summit of {m} was opened last spring.",
    "Climbing {m} without supplemental oxygen is extremely risky.",
    "The documentary about {m} won several international awards.",
    "They got engaged at the foot of {m} during sunrise.",
    "Rescue teams were dispatched to {m} after the avalanche warning.",
    "{m} towers over the surrounding valleys at dawn.",
    "The trail up {m} is closed during the winter months.",
    "Geologists have studied the volcanic history of {m} for decades.",
    "My grandfather told me stories about his trek near {m}.",
    "The flight offered a stunning aerial view of {m}.",
    "Photographers gather every morning to capture {m} at sunrise.",
    "The national park surrounding {m} is home to rare wildlife.",
    "Melting snow from {m} feeds several major rivers.",
    "An earthquake triggered rockfalls on the slopes of {m}.",
    "The indigenous people consider {m} a sacred place.",
    "We camped at 4,000 meters on the slopes of {m}.",
    "The cable car takes visitors halfway up {m}.",
    "Is {m} harder to climb than {m2}?",
    "Both {m} and {m2} are on my bucket list.",
    "After summiting {m}, the team set their sights on {m2}.",
    "{m} is taller than {m2} by several hundred meters.",
    "The route traverses between {m} and {m2}.",
]

# Negative sentences: no mountains at all, PLUS "hard negatives" that contain
# words like "mount", "peak", "rock" in non-entity senses, and other named
# entities (people, cities) so the model does not over-trigger.
NEGATIVE_SENTENCES = [
    "The stock market reached a new peak this quarter.",
    "She decided to mount the painting on the living room wall.",
    "Interest in electric vehicles is climbing rapidly this year.",
    "The dessert was a mountain of whipped cream and berries.",
    "He faced a mountain of paperwork after the holidays.",
    "Rock music was extremely popular in the seventies.",
    "The company hit rock bottom before the new CEO arrived.",
    "Traffic peaks at around six in the evening downtown.",
    "Sarah moved from Denver to Portland for her new job.",
    "The Rocky road ice cream is my favorite flavor.",
    "Paris and London remain the most visited cities in Europe.",
    "Dr. Hill presented her research at the conference in Geneva.",
    "The soldiers had to mount their horses before dawn.",
    "Everest Insurance reported strong earnings this quarter.",  # tricky org
    "Mr. Fuji was a famous professional wrestler in the eighties.",  # person
    "The submarine descended to the bottom of the trench.",
    "Prices climbed steadily throughout the summer season.",
    "The lawyer buried the jury under a mountain of evidence.",
    "Our new office has a great view of the river and the harbor.",
    "The chef piled the fries into a small mountain on the plate.",
    "Climbing the corporate ladder took her nearly a decade.",
    "The band played on a stage shaped like a giant rock.",
    "His ambitions peaked early in his political career.",
    "The museum mounted a new exhibition about ocean life.",
    "They drove through the desert for hours without seeing anyone.",
    "The valley of the river was flooded after the storm.",
    "Denver is known as the Mile High City.",
    "The team celebrated their victory at a rooftop bar.",
    "Snow White is a classic fairy tale loved by children.",
    "The glacier mints were his favorite candy as a child.",
]


def tokenize(text: str):
    """Simple whitespace + punctuation tokenizer.
    Punctuation becomes its own token.
    Hyphens/apostrophes INSIDE a word are kept,
    but trailing punctuation is split off.
    Consistency between gazetteer tokenization and sentence tokenization
    is what makes exact-match labeling reliable."""
    return re.findall(r"\w+(?:['\-]\w+)*|[^\w\s]", text)


def label_sentence(template: str, m1: str, m2: str | None = None):
    """Fill the template and produce BIO labels by tracking where the
    mountain name tokens land inside the final token sequence."""
    text = template.replace("{m}", m1)
    if m2 is not None:
        text = text.replace("{m2}", m2)
    tokens = tokenize(text)
    labels = ["O"] * len(tokens)

    for name in filter(None, [m1, m2]):
        name_toks = tokenize(name)
        n = len(name_toks)
        for i in range(len(tokens) - n + 1):
            if tokens[i:i + n] == name_toks and labels[i] == "O":
                labels[i] = "B-MOUNTAIN"
                for j in range(1, n):
                    labels[i + j] = "I-MOUNTAIN"
    return tokens, labels


def generate(n_positive: int, n_negative: int, seed: int = 42):
    random.seed(seed)
    records, seen = [], set()

    while sum(1 for r in records if "B-MOUNTAIN" in r["ner_tags"]) < n_positive:
        tpl = random.choice(POSITIVE_TEMPLATES)
        m1 = random.choice(MOUNTAINS)
        m2 = random.choice(MOUNTAINS) if "{m2}" in tpl else None
        if m2 == m1:
            continue
        tokens, labels = label_sentence(tpl, m1, m2)
        key = tuple(tokens)
        if key in seen:
            continue
        seen.add(key)
        records.append({"tokens": tokens, "ner_tags": labels})

    pool = NEGATIVE_SENTENCES * (n_negative // len(NEGATIVE_SENTENCES) + 1)
    random.shuffle(pool)
    for sent in pool[:n_negative]:
        tokens = tokenize(sent)
        records.append({"tokens": tokens, "ner_tags": ["O"] * len(tokens)})

    random.shuffle(records)
    return records


def entity_aware_split(records, train=0.8, val=0.1, seed=42):
    """Split so that some mountain names appear ONLY in val/test."""
    random.seed(seed)
    holdout_names = set(random.sample(MOUNTAINS, k=max(8, len(MOUNTAINS) // 10)))

    def contains_holdout(rec):
        joined = " ".join(rec["tokens"])
        return any(name in joined for name in holdout_names)

    holdout = [r for r in records if contains_holdout(r)]
    rest = [r for r in records if not contains_holdout(r)]
    random.shuffle(rest)
    random.shuffle(holdout)

    n_train = int(len(rest) * (train / (train + val + (1 - train - val))))
    n_train = int(len(records) * train)
    train_set = rest[:n_train]
    remaining = rest[n_train:]
    val_set = remaining + holdout[: len(holdout) // 2]
    test_set = holdout[len(holdout) // 2:]
    return train_set, val_set, test_set, sorted(holdout_names)


def save_jsonl(records, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_conll(records, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            for tok, lab in zip(r["tokens"], r["ner_tags"]):
                f.write(f"{tok}\t{lab}\n")
            f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_positive", type=int, default=1800)
    ap.add_argument("--n_negative", type=int, default=600)
    ap.add_argument("--out_dir", type=str, default="data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = generate(args.n_positive, args.n_negative, args.seed)
    train_set, val_set, test_set, holdout = entity_aware_split(records)

    for name, split in [("train", train_set), ("val", val_set), ("test", test_set)]:
        save_jsonl(split, out / f"{name}.jsonl")
        save_conll(split, out / f"{name}.conll")

    stats = {
        "total": len(records),
        "train": len(train_set),
        "val": len(val_set),
        "test": len(test_set),
        "unseen_entities_in_val_test": holdout,
        "label_scheme": ["O", "B-MOUNTAIN", "I-MOUNTAIN"],
    }
    with open(out / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
