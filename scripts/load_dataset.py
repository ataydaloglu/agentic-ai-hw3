"""Read the dataset. This is the only file that reads the dataset files."""

import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
INFO_FILE = PROJECT_DIR / "dataset info" / "dataset_info.txt"

# table -> field that holds the record's name
NAME_FIELDS = {"faculty": "name", "courses": "title", "projects": "title"}


def load_tables():
    """Return {table name: list of records}."""
    tables = {}
    for table in NAME_FIELDS:
        with open(DATASET_DIR / f"{table}.csv", newline="", encoding="utf-8") as file:
            tables[table] = list(csv.DictReader(file))
    return tables


def load_questions(split):
    """Return the questions of one split: "train" or "test"."""
    with open(DATASET_DIR / f"{split}_questions.json", encoding="utf-8") as file:
        return json.load(file)


def load_dataset_info():
    """Return the text that tells the model the request format and record fields."""
    return INFO_FILE.read_text(encoding="utf-8").strip()
