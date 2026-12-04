"""Ask the agent your own questions about the university, with the model you select.

    python ask_agent.py
The agent uses the tools as in evaluation (greedy decoding, at most 4 tool calls).
Dataset questions are checked against their reference answer (ground truth).
"""

from transformers.utils import logging

from agent import run_episode
from evaluate import describe
from load_dataset import PROJECT_DIR, load_questions
from run_model import make_generator
from setup_model import load_model

ADAPTER = PROJECT_DIR / "training" / "adapter"
MODELS = {"1": ("Qwen without training", None), "2": ("Qwen + trained LoRA adapter", ADAPTER)}

# Hide the loading progress bar and the harmless warning that greedy decoding
# ignores Qwen's own sampling settings.
logging.set_verbosity_error()
logging.disable_progress_bar()


def choose(prompt, options):
    """Ask until one of the options is typed. Ctrl+Z / end of input quits."""
    while True:
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            raise SystemExit
        if answer in options:
            return answer


def select_model():
    print("Select model:")
    for key, (name, _) in MODELS.items():
        print(f"  {key}) {name}")
    while True:
        name, adapter = MODELS[choose("Model (1/2): ", MODELS)]
        if adapter and not (adapter / "adapter_model.safetensors").exists():
            print(f"No adapter in {adapter}. Run train.py first.")
            continue
        return name, adapter


def show_steps(steps):
    for role, text in steps:
        label = "model" if role == "model" else "tool "
        for i, line in enumerate(text.splitlines() or [""]):
            print(f"  {label if i == 0 else '     '} | {line}")


def show_result(episode, item):
    print(f"Model:        {episode.answer if episode.answer is not None else '(no answer)'}")
    calls = f"tool calls: {episode.tool_calls}, invalid: {episode.invalid_calls}"
    if item is None:
        print("Ground truth: unknown (not a dataset question, cannot be checked)")
        print(f"({calls})")
        return
    result = describe(item, episode)
    print(f"Ground truth: {item['answer']}")
    print(f"Correct:      {'yes' if result['correct'] else 'no'}  ({calls}, reward: {result['reward']:.2f})")


if __name__ == "__main__":
    name, adapter = select_model()
    steps_on = choose("Show steps? (y/n): ", ("y", "n")) == "y"
    model, tokenizer = load_model(adapter)
    generate = make_generator(model, tokenizer, sample=False)
    # Dataset questions, so that their reference answers can be checked.
    known = {q["question"].lower(): q for split in ("train", "test") for q in load_questions(split)}

    print(f"\n{name}. Ask a question; an empty line quits. Examples:")
    for item in load_questions("test")[:3]:
        print(f"  {item['question']}")

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            break
        if not question:
            break
        episode = run_episode(generate, tokenizer, question)
        if steps_on:
            show_steps(episode.steps)
        show_result(episode, known.get(question.lower()))
