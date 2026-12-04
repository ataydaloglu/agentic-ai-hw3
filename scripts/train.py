"""Train the LoRA weights with REINFORCE on the 30 training questions.

    python train.py      -> 100 updates (python train.py 2 for a short trial)
        -> training/train_log.jsonl   one line per update
        -> training/episodes.jsonl    every episode, with its advantage
        -> training/adapter/          the final LoRA adapter
        -> training/settings.json

Each update: sample EPISODES_PER_UPDATE episodes without gradients, then
recompute their log-probabilities with gradients, and take one optimizer step.
The model stays in eval mode: LoRA has no dropout, so nothing changes, and
model.train() would look for kernels online (see setup_model.py).
"""

import json
import random
import sys
import time

import torch

from agent import run_episode
from evaluate import describe
from load_dataset import PROJECT_DIR, load_questions
from reinforce import MovingBaseline, assistant_log_prob
from run_model import make_generator
from setup_model import LORA_CONFIG, MODEL_NAME, add_lora, load_model

UPDATES = 100
EPISODES_PER_UPDATE = 4
LEARNING_RATE = 2e-5
MAX_GRAD_NORM = 1.0
BASELINE_DECAY = 0.9
SAVE_EVERY = 25
SEED = 0
OUTPUT_DIR = PROJECT_DIR / "training"


def question_stream(items):
    """Yield the questions forever, reshuffled after every pass."""
    while True:
        items = random.sample(items, len(items))
        yield from items


def update_log(update, results, loss, grad_norm, baseline, seconds):
    def count(key, difficulty=None):
        return sum(r[key] for r in results if difficulty in (None, r["difficulty"]))

    return {
        "update": update,
        "mean_reward": round(count("reward") / len(results), 3),
        "baseline": round(baseline, 3),
        "loss": round(loss, 3),
        "grad_norm": round(grad_norm, 3),
        "correct": count("correct"),
        "easy_correct": f"{count('correct', 'easy')}/{sum(r['difficulty'] == 'easy' for r in results)}",
        "hard_correct": f"{count('correct', 'hard')}/{sum(r['difficulty'] == 'hard' for r in results)}",
        "tool_calls": count("tool_calls"),
        "invalid_calls": count("invalid_calls"),
        "seconds": round(seconds, 1),
    }


def save_settings(updates):
    settings = {
        "model": MODEL_NAME,
        "updates": updates,
        "episodes_per_update": EPISODES_PER_UPDATE,
        "learning_rate": LEARNING_RATE,
        "max_grad_norm": MAX_GRAD_NORM,
        "baseline_decay": BASELINE_DECAY,
        "seed": SEED,
        "decoding": "sampling, temperature 1.0, no top-k / top-p",
        "lora": {
            "r": LORA_CONFIG.r,
            "alpha": LORA_CONFIG.lora_alpha,
            "dropout": LORA_CONFIG.lora_dropout,
            "target_modules": sorted(LORA_CONFIG.target_modules),
        },
    }
    (OUTPUT_DIR / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def train(updates):
    random.seed(SEED)
    torch.manual_seed(SEED)
    model, tokenizer = load_model()
    model = add_lora(model)
    generate = make_generator(model, tokenizer, sample=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    baseline = MovingBaseline(BASELINE_DECAY)
    questions = question_stream(load_questions("train"))

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_settings(updates)
    with open(OUTPUT_DIR / "train_log.jsonl", "w", encoding="utf-8") as log_file, \
         open(OUTPUT_DIR / "episodes.jsonl", "w", encoding="utf-8") as episode_file:
        for update in range(1, updates + 1):
            start = time.time()
            results, total_loss = [], 0.0
            for _ in range(EPISODES_PER_UPDATE):
                item = next(questions)
                episode = run_episode(generate, tokenizer, item["question"])  # no gradients
                result = describe(item, episode)
                advantage = baseline.advantage(result["reward"])
                if advantage != 0:  # a zero advantage gives a zero gradient
                    # Average over the episodes of one update.
                    loss = -advantage * assistant_log_prob(model, episode) / EPISODES_PER_UPDATE
                    loss.backward()  # gradients add up until the optimizer step
                    total_loss += loss.item()
                results.append(result)
                record = {"update": update, "advantage": round(advantage, 3), **result}
                episode_file.write(json.dumps(record) + "\n")

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM).item()
            optimizer.step()
            optimizer.zero_grad()

            line = update_log(update, results, total_loss, grad_norm, baseline.value, time.time() - start)
            log_file.write(json.dumps(line) + "\n")
            log_file.flush()
            episode_file.flush()
            print(line)
            if update % SAVE_EVERY == 0 or update == updates:
                model.save_pretrained(OUTPUT_DIR / "adapter")

    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else UPDATES)
