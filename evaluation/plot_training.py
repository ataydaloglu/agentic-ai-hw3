"""Draw the training curves from training/train_log.jsonl and episodes.jsonl.

    python plot_training.py  -> training/training_curves.png
Episode values are noisy, so each curve is a moving average over WINDOW episodes.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"
WINDOW = 40  # episodes (10 updates)


def read_jsonl(name):
    with open(TRAINING_DIR / name, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def moving_average(episodes, value):
    """Return (update, average of value over the last WINDOW episodes) points."""
    points = []
    for end in range(1, len(episodes) + 1):
        group = episodes[max(0, end - WINDOW):end]
        values = [value(e) for e in group if value(e) is not None]
        if values:
            points.append((episodes[end - 1]["update"], sum(values) / len(values)))
    return zip(*points)


def main():
    log, episodes = read_jsonl("train_log.jsonl"), read_jsonl("episodes.jsonl")
    figure, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    top.plot(*moving_average(episodes, lambda e: e["reward"]), label=f"reward ({WINDOW}-episode average)")
    top.plot([r["update"] for r in log], [r["baseline"] for r in log], label="moving-average baseline")
    top.set_ylabel("reward")

    for difficulty in ("easy", "hard"):
        accuracy = lambda e, d=difficulty: e["correct"] if e["difficulty"] == d else None
        middle.plot(*moving_average(episodes, accuracy), label=f"{difficulty} questions")
    middle.set_ylabel("accuracy")

    bottom.plot(*moving_average(episodes, lambda e: e["tool_calls"]), label="tool calls per episode")
    bottom.plot(*moving_average(episodes, lambda e: e["invalid_calls"]), label="invalid requests per episode")
    bottom.set_ylabel("count")
    bottom.set_xlabel("update")

    for axis in (top, middle, bottom):
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    path = TRAINING_DIR / "training_curves.png"
    figure.savefig(path, dpi=120)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
