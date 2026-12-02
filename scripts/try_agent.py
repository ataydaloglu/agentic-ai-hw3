"""Try the agent on the first training questions.

    python try_agent.py 5  -> the first 5 questions (3 if no number is given)
"""

import sys

from evaluate import run_questions
from load_dataset import load_questions
from run_model import make_generator
from setup_model import load_model

if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    items = load_questions("train")[:count]

    model, tokenizer = load_model()
    generate = make_generator(model, tokenizer, sample=False)
    for result in run_questions(generate, tokenizer, items):
        print(f"\nQuestion: {result['question']}")
        for step in result["steps"]:
            print(f"  {step['role']}: {step['text']}")
        print(
            f"  correct: {result['correct']} "
            f"(reference: {result['reference']}), calls: {result['tool_calls']}, "
            f"invalid: {result['invalid_calls']}, "
            f"reward: {result['reward']:.2f}, "
            f"tokens: {result['tokens']}"
        )
