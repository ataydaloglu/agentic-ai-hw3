"""Before training: how often does sampling solve the training questions?

REINFORCE can only strengthen behaviour that sampling sometimes produces.
    python sampling_check.py 8  -> 8 tries per question (default 8)
"""

import json
import sys
from collections import defaultdict

import torch

from evaluate import run_questions
from load_dataset import PROJECT_DIR, load_questions
from run_model import make_generator
from setup_model import load_model

OUTPUT = PROJECT_DIR / "evaluation" / "sampling_check.json"

if __name__ == "__main__":
    tries = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    torch.manual_seed(0)
    model, tokenizer = load_model()
    generate = make_generator(model, tokenizer, sample=True)
    items = load_questions("train") * tries

    results = list(run_questions(generate, tokenizer, items))
    by_question = defaultdict(list)
    for r in results:
        by_question[(r["difficulty"], r["id"])].append(r)

    for difficulty in ("easy", "hard"):
        group = [r for r in results if r["difficulty"] == difficulty]
        solved = [q for (d, q), rs in by_question.items() if d == difficulty and any(r["correct"] for r in rs)]
        print(
            f"{difficulty}: {sum(r['correct'] for r in group)}/{len(group)} correct, "
            f"{len(solved)}/{len(group) // tries} questions solved at least once, "
            f"average calls {sum(r['tool_calls'] for r in group) / len(group):.2f}, "
            f"invalid {sum(r['invalid_calls'] for r in group)}, "
            f"average reward {sum(r['reward'] for r in group) / len(group):.3f}"
        )
    print(f"longest episode: {max(r['tokens'] for r in results)} tokens")

    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {OUTPUT}")
