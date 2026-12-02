"""Check an answer and compute the reward of one interaction."""

import re

TOOL_CALL_COST = 0.05


def _normalize(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 180,000 -> 180000
    return " ".join(text.lower().split()).rstrip(".").strip()


def is_correct(answer, reference):
    return answer is not None and _normalize(answer) == _normalize(reference)


def compute_reward(episode, reference):
    correct = 1.0 if is_correct(episode.answer, reference) else 0.0
    return correct - TOOL_CALL_COST * episode.tool_calls
