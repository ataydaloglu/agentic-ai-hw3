"""Generate 30 training and 20 test questions from the CSV database.

Each question asks for one fact (a field of one record). No fact is used twice,
so a test answer can never be memorized from a training question.
"""

import json
import random
from collections import Counter

from generate_dataset import STUDENT_ID
from load_dataset import DATASET_DIR, NAME_FIELDS, load_tables

# Number of questions per kind. One-step questions need one read_record call,
# two-step questions need two (course/project -> faculty).
SPLITS = {
    "train": {
        "faculty": 4, "course": 8, "project": 3,
        "course_to_faculty": 10, "project_to_faculty": 5,
    },
    "test": {
        "faculty": 3, "course": 5, "project": 2,
        "course_to_faculty": 7, "project_to_faculty": 3,
    },
}

# Fields that are easy to guess (email, project topic, semester) are not asked.
TEMPLATES = {
    "faculty": {
        "department": "Which department does {0} belong to?",
        "title": "What is the academic title of {0}?",
        "office": "What is the office of {0}?",
    },
    "course": {
        "credits": "How many credits is the course {0}?",
        "room": "In which room is the course {0} taught?",
    },
    "project": {
        "budget": "What is the budget of the project {0}?",
        "start_year": "In which year did the project {0} start?",
    },
    "course_to_faculty": {
        "name": "Who is the instructor of {0}?",
        "department": "Which department does the instructor of {0} belong to?",
        "title": "What is the academic title of the instructor of {0}?",
        "office": "What is the office of the instructor of {0}?",
    },
    "project_to_faculty": {
        "name": "Who leads the project {0}?",
        "department": "Which department does the leader of the project {0} belong to?",
        "title": "What is the academic title of the leader of the project {0}?",
        "office": "What is the office of the leader of the project {0}?",
    },
}

# kind -> (starting table, link to faculty or None)
SOURCES = {
    "faculty": ("faculty", None),
    "course": ("courses", None),
    "project": ("projects", None),
    "course_to_faculty": ("courses", "instructor_id"),
    "project_to_faculty": ("projects", "lead_id"),
}


def candidates(tables, kind):
    """List every possible question of one kind."""
    table, link = SOURCES[kind]
    name_field = NAME_FIELDS[table]
    faculty = {row["id"]: row for row in tables["faculty"]}
    result = []
    for row in tables[table]:
        target = faculty[row[link]] if link else row
        records = [row["id"], target["id"]] if link else [row["id"]]
        for field, template in TEMPLATES[kind].items():
            result.append({
                "difficulty": "hard" if link else "easy",  # two-step vs one-step, never shown to the model
                "kind": kind,
                "question": template.format(row[name_field]),
                "answer": target[field],
                "field": field,
                "records": records,  # reference path, never shown to the model
            })
    return result


def generate(tables, seed):
    rng = random.Random(seed)
    used_facts = set()
    splits = {name: [] for name in SPLITS}
    # Project questions first: they have the smallest pool to choose from.
    for kind in ["project_to_faculty", "project", "course_to_faculty", "course", "faculty"]:
        pool = candidates(tables, kind)
        rng.shuffle(pool)
        for split, counts in SPLITS.items():
            used_fields = Counter()
            for _ in range(counts[kind]):
                free = [q for q in pool if (q["records"][-1], q["field"]) not in used_facts]
                # Prefer the field asked least so far to keep the types balanced.
                question = min(free, key=lambda q: used_fields[q["field"]])
                used_facts.add((question["records"][-1], question["field"]))
                used_fields[question["field"]] += 1
                splits[split].append(question)
    for split, questions in splits.items():
        rng.shuffle(questions)
        splits[split] = [
            {"id": f"{split}_{i:02}", **question} for i, question in enumerate(questions, 1)
        ]
    return splits


def save(splits):
    for split, questions in splits.items():
        path = DATASET_DIR / f"{split}_questions.json"
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            json.dump(questions, file, indent=2)
            file.write("\n")
        print(f"{path.name}: {len(questions)} questions")


if __name__ == "__main__":
    save(generate(load_tables(), STUDENT_ID))
