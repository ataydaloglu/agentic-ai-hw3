"""Generate the university database (10 faculty, 10 courses, 5 projects).

The student ID is the random seed, so every run writes identical CSV files.
"""

import csv
import random

from load_dataset import DATASET_DIR

STUDENT_ID = 2026776021

FIRST_NAMES = [
    "Elena", "Marcus", "Priya", "Daniel", "Sofia", "Adrian", "Leila", "Victor",
    "Naomi", "Oscar", "Clara", "Hugo", "Amara", "Felix", "Irene", "Julian",
]
LAST_NAMES = [
    "Marsh", "Bennett", "Nair", "Whitfield", "Rossi", "Keller", "Haddad", "Novak",
    "Okafor", "Pemberton", "Fontaine", "Diallo", "Brandt", "Castell", "Thorne", "Varga",
]
DEPARTMENTS = [
    "Computer Science", "Mathematics", "Physics", "Electrical Engineering", "Biology",
]
TITLES = ["Professor", "Associate Professor", "Assistant Professor", "Lecturer"]
COURSE_TITLES = [
    "Machine Learning", "Data Structures", "Operating Systems", "Database Systems",
    "Linear Algebra", "Probability Theory", "Number Theory", "Quantum Mechanics",
    "Thermodynamics", "Astrophysics", "Circuit Analysis", "Control Systems",
    "Molecular Genetics", "Cell Biology",
]
PROJECTS = [
    ("Smart Campus Energy", "Energy Optimization"),
    ("Trustworthy Language Agents", "Natural Language Processing"),
    ("Secure Cloud Storage", "Cybersecurity"),
    ("Random Graph Atlas", "Graph Theory"),
    ("Dark Matter Survey", "Cosmology"),
    ("Solar Wind Monitor", "Plasma Physics"),
    ("Autonomous Drone Fleet", "Robotics"),
    ("Wireless Sensor Grid", "Wireless Communication"),
    ("Coral Reef Recovery", "Marine Ecology"),
    ("Protein Folding Map", "Structural Biology"),
]
SEMESTERS = ["Fall", "Spring"]


def generate(seed):
    rng = random.Random(seed)

    first_names = rng.sample(FIRST_NAMES, 10)
    last_names = rng.sample(LAST_NAMES, 10)
    departments = DEPARTMENTS * 2
    rng.shuffle(departments)
    offices = rng.sample([f"{b}-{n}" for b in "BCD" for n in range(201, 240)], 10)

    faculty = []
    for i in range(10):
        first, last = first_names[i], last_names[i]
        faculty.append({
            "id": f"F{i + 1:02}",
            "name": f"{first} {last}",
            "department": departments[i],
            "title": rng.choice(TITLES),
            "office": offices[i],
            "email": f"{first}.{last}@uni.example".lower(),
        })
    faculty_ids = [row["id"] for row in faculty]

    # Instructors and leads are independent of the subject on purpose: otherwise
    # the model could guess a department from a title without using the tools.
    instructors = rng.sample(faculty_ids, 10)
    rooms = rng.sample([f"A-{n}" for n in range(101, 140)], 10)
    courses = []
    for i, title in enumerate(rng.sample(COURSE_TITLES, 10)):
        courses.append({
            "id": f"C{i + 1:02}",
            "title": title,
            "instructor_id": instructors[i],
            "credits": rng.randint(2, 5),
            "semester": rng.choice(SEMESTERS),
            "room": rooms[i],
        })

    leads = rng.sample(faculty_ids, 5)
    projects = []
    for i, (title, topic) in enumerate(rng.sample(PROJECTS, 5)):
        projects.append({
            "id": f"P{i + 1:02}",
            "title": title,
            "lead_id": leads[i],
            "topic": topic,
            "budget": rng.randrange(40_000, 300_001, 5_000),
            "start_year": rng.randint(2018, 2025),
        })

    return {"faculty": faculty, "courses": courses, "projects": projects}


def save(tables, output_dir=DATASET_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        path = output_dir / f"{name}.csv"
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path.name}: {len(rows)} records")


if __name__ == "__main__":
    save(generate(STUDENT_ID))
