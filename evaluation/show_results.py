"""Write the saved evaluation results to one readable file, grouped by system prompt.

    python show_results.py
        -> before training summary/before_training_summary.md
    python show_results.py after_training
        -> after training summary/after_training_summary.md
"""

import json
import sys
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent

# key in the saved summary -> (column title, unit)
COLUMNS = {
    "accuracy_percent": ("Accuracy", "%"),
    "average_tool_calls": ("Average tool calls", ""),
    "invalid_request_percent": ("Invalid requests", "%"),
    "easy_accuracy_percent": ("Easy accuracy", "%"),
    "hard_accuracy_percent": ("Hard accuracy", "%"),
    "average_reward": ("Average reward", ""),
}


def results_dir(name):
    return EVALUATION_DIR / f"{name.replace('_', ' ')} results"


def summary_path(name):
    return EVALUATION_DIR / f"{name.replace('_', ' ')} summary" / f"{name}_summary.md"


def group_by_prompt(paths):
    """Return {system prompt: list of (file name, summary)}."""
    groups = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        prompt = "\n".join(report["settings"]["system_prompt"])
        adapter = report["settings"].get("adapter")
        label = path.name + (f" ({adapter['path']}, {adapter['sha256']})" if adapter else "")
        groups.setdefault(prompt, []).append((label, report["summary"]))
    return groups


def make_row(cells):
    return "| " + " | ".join(cells) + " |"


def make_report(name, groups):
    lines = [f"# {name.replace('_', ' ').capitalize()} results"]
    for number, (prompt, group) in enumerate(groups.items(), 1):
        titles = ["File"] + [title for title, _ in COLUMNS.values()]
        lines += ["", f"## System prompt {number}", ""]
        lines += [make_row(titles), make_row(["---"] * len(titles))]
        for file_name, summary in group:
            values = [f"{summary[key]}{unit}" for key, (_, unit) in COLUMNS.items()]
            lines.append(make_row([file_name] + values))
        lines += ["", "```text", prompt, "```"]
    return "\n".join(lines) + "\n"


def write_summary(name):
    """Build the summary file from the saved JSON results and return its path."""
    folder = results_dir(name)
    # Sort by number, so that 10 comes after 9.
    paths = sorted(folder.glob(f"{name}_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    if not paths:
        sys.exit(f"No {name}_*.json files in {folder}")
    output = summary_path(name)
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        make_report(name, group_by_prompt(paths)), encoding="utf-8", newline="\n"
    )
    return output


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "before_training"
    print(f"Saved to {write_summary(name)}")
