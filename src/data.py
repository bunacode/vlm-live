"""TextVQA validation subset loading and VQA-style answer scoring."""

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, load_dataset
from PIL import Image

DATASET_ID = "lmms-lab/textvqa"
SPLIT = "validation"
DEFAULT_SUBSET_PATH = Path("results/subset_ids.json")


@dataclass
class VQASample:
    question_id: str
    image: Image.Image
    question: str
    answers: list[str]  # the 10 human answers


def load_split() -> Dataset:
    return load_dataset(DATASET_ID, split=SPLIT)


def make_subset_ids(dataset: Dataset, size: int, seed: int) -> list[str]:
    all_ids = sorted(str(qid) for qid in dataset["question_id"])
    return sorted(random.Random(seed).sample(all_ids, size))


def save_subset_ids(ids: list[str], path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": DATASET_ID, "split": SPLIT, "seed": seed, "question_ids": ids}
    path.write_text(json.dumps(payload, indent=1))


def load_subset_ids(path: Path) -> list[str]:
    return json.loads(path.read_text())["question_ids"]


def load_subset(ids: list[str]) -> list[VQASample]:
    dataset = load_split()
    wanted = set(ids)
    row_indices = [i for i, qid in enumerate(dataset["question_id"]) if str(qid) in wanted]
    rows = dataset.select(row_indices)
    samples = [
        VQASample(str(r["question_id"]), r["image"].convert("RGB"), r["question"], r["answers"])
        for r in rows
    ]
    order = {qid: i for i, qid in enumerate(ids)}
    return sorted(samples, key=lambda s: order[s.question_id])


# --- VQA accuracy -----------------------------------------------------------
# Follows the official VQA evaluation: normalize answers, then average
# min(1, matches / 3) over the 10 leave-one-annotator-out subsets.

_NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_CONTRACTIONS = {
    "dont": "don't", "doesnt": "doesn't", "isnt": "isn't", "arent": "aren't",
    "cant": "can't", "wont": "won't", "im": "i'm", "ive": "i've", "youre": "you're",
    "thats": "that's", "whats": "what's", "wasnt": "wasn't", "didnt": "didn't",
}
_PUNCTUATION = ";/[]\"{}()=+\\_-><@`,?!*#%^&$"


def normalize_answer(answer: str) -> str:
    text = answer.replace("\n", " ").replace("\t", " ").strip().lower()
    # Drop periods except decimal points ("3.5" keeps its period, "10." loses it).
    text = re.sub(r"\.(?!\d)", "", text)
    for mark in _PUNCTUATION:
        text = text.replace(mark, " ")
    words = []
    for word in text.split():
        word = _NUMBER_WORDS.get(word, word)
        if word not in _ARTICLES:
            words.append(_CONTRACTIONS.get(word, word))
    return " ".join(words)


def vqa_accuracy(prediction: str, human_answers: list[str]) -> float:
    pred = normalize_answer(prediction)
    gold = [normalize_answer(a) for a in human_answers]
    scores = []
    for left_out in range(len(gold)):
        others = gold[:left_out] + gold[left_out + 1:]
        scores.append(min(1.0, sum(a == pred for a in others) / 3))
    return sum(scores) / len(scores)
