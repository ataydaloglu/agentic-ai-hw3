"""The two tools the agent can use on the university database."""

import re

from load_dataset import NAME_FIELDS, load_tables

# table -> label shown to the model
LABELS = {"faculty": "Faculty", "courses": "Course", "projects": "Project"}
MAX_RESULTS = 5

# Words that say nothing about which record is meant.
IGNORED_WORDS = {
    "a", "an", "and", "does", "in", "is", "of", "the", "to", "what", "which", "who",
    "course", "project", "faculty", "instructor", "leader", "professor",
}


class ToolError(ValueError):
    """The request is invalid. The message is shown to the model."""


RECORDS = {}  # id -> complete record
NAMES = {}    # id -> (label, name)
for table, rows in load_tables().items():
    for row in rows:
        RECORDS[row["id"]] = row
        NAMES[row["id"]] = (LABELS[table], row[NAME_FIELDS[table]])


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def search(query):
    """Return the records whose name best matches the query.

    Only the ID, type and name are returned, so the model must call read_record
    to see any other field. An empty list means that nothing matched.
    """
    if not query.strip():
        raise ToolError("search needs a query")
    wanted = _words(query) - IGNORED_WORDS
    scores = {id_: len(wanted & _words(name)) for id_, (_, name) in NAMES.items()}
    best = max(scores.values())
    if best == 0:
        return []
    return [
        {"id": id_, "description": f"{label}: {name}"}
        for id_, (label, name) in NAMES.items()
        if scores[id_] == best
    ][:MAX_RESULTS]


def read_record(id):
    """Return the complete record with this ID."""
    key = id.strip().upper()
    if key not in RECORDS:
        raise ToolError(f"unknown record ID: {id.strip()}")
    return dict(RECORDS[key])


if __name__ == "__main__":
    print(search("Machine Learning"))
    print(read_record("C02"))
