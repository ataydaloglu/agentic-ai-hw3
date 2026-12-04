"""Evaluate the model on the 20 test questions and save the results.

    python evaluate.py
        -> before training results/before_training_<i>.json
        -> before training summary/before_training_summary.md
    python evaluate.py training/adapter
        -> the same, as after_training (the adapter is loaded, not merged)
    The same system prompt and adapter update their earlier file.
    Anything new gets the next number.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

from peft import PeftModel

from agent import MAX_TOOL_CALLS, SYSTEM_PROMPT, run_episode
from load_dataset import PROJECT_DIR, load_questions
from reward import compute_reward, is_correct
from run_model import MAX_NEW_TOKENS, make_generator
from setup_model import MODEL_NAME, load_model

# show_results.py is in the evaluation folder.
sys.path.append(str(PROJECT_DIR / "evaluation"))
from show_results import results_dir, write_summary


def describe(item, episode):
    """Return the result of one finished episode as a dictionary."""
    return {
        "id": item["id"],
        "difficulty": item["difficulty"],
        "question": item["question"],
        "reference": item["answer"],
        "answer": episode.answer,
        "correct": is_correct(episode.answer, item["answer"]),
        "tool_calls": episode.tool_calls,
        "invalid_calls": episode.invalid_calls,
        "reward": round(compute_reward(episode, item["answer"]), 2),
        "tokens": len(episode.token_ids),
        "steps": [{"role": role, "text": text} for role, text in episode.steps],
    }


def run_questions(generate, tokenizer, items):
    """Let the agent answer each question. Yields one result per question."""
    for item in items:
        # Only the question text goes to the agent, never the reference answer.
        yield describe(item, run_episode(generate, tokenizer, item["question"]))


def _percent(part, whole):
    return round(100 * part / whole, 1) if whole else 0.0


def summarize(results):
    def accuracy(group):
        return _percent(sum(r["correct"] for r in group), len(group))

    calls = sum(r["tool_calls"] for r in results)
    return {
        "questions": len(results),
        "accuracy_percent": accuracy(results),
        "average_tool_calls": round(calls / len(results), 2),
        # All invalid requests divided by all requests, over every question.
        "invalid_request_percent": _percent(sum(r["invalid_calls"] for r in results), calls),
        "easy_accuracy_percent": accuracy([r for r in results if r["difficulty"] == "easy"]),
        "hard_accuracy_percent": accuracy([r for r in results if r["difficulty"] == "hard"]),
        "average_reward": round(sum(r["reward"] for r in results) / len(results), 3),
    }


def adapter_info(path):
    """Describe an adapter. The hash tells apart two trainings saved in the same folder."""
    if path is None:
        return None
    weights = (Path(path) / "adapter_model.safetensors").read_bytes()
    return {"path": Path(path).resolve().relative_to(PROJECT_DIR).as_posix(),
            "sha256": hashlib.sha256(weights).hexdigest()[:12]}


def _result_path(name, system_prompt, adapter):
    """Return the file of an earlier run with the same system prompt and adapter.

    If there is none, return a new file with the next number.
    """
    folder = results_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    numbered = {}  # number -> path
    for path in folder.iterdir():
        match = re.fullmatch(rf"{name}_(\d+)\.json", path.name)
        if match:
            numbered[int(match.group(1))] = path
    for number in sorted(numbered):
        settings = json.loads(numbered[number].read_text(encoding="utf-8"))["settings"]
        if settings["system_prompt"] == system_prompt and settings.get("adapter") == adapter:
            return numbered[number]
    return folder / f"{name}_{max(numbered, default=0) + 1}.json"


def save_results(results, name, adapter=None):
    system_prompt = SYSTEM_PROMPT.splitlines()  # one list item per line
    path = _result_path(name, system_prompt, adapter)
    report = {
        "settings": {
            "model": MODEL_NAME,
            "adapter": adapter,
            "decoding": "greedy (sample=False)",
            "max_new_tokens_per_turn": MAX_NEW_TOKENS,
            "max_tool_calls": MAX_TOOL_CALLS,
            "system_prompt": system_prompt,
        },
        "summary": summarize(results),
        "results": results,
    }
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    return path


if __name__ == "__main__":
    adapter_path = sys.argv[1] if len(sys.argv) > 1 else None
    model, tokenizer = load_model()
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)  # not merged
        model.eval()
    generate = make_generator(model, tokenizer, sample=False)
    results = list(run_questions(generate, tokenizer, load_questions("test")))
    name = "after_training" if isinstance(model, PeftModel) else "before_training"
    path = save_results(results, name, adapter_info(adapter_path))
    for key, value in summarize(results).items():
        print(f"{key}: {value}")
    print(f"Saved to {path}")
    print(f"Saved to {write_summary(name)}")
