"""Make the model write text. Run this file to chat with it (without tools)."""

import torch
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

from setup_model import load_model

MAX_NEW_TOKENS = 48        # one agent turn
MAX_NEW_TOKENS_CHAT = 256  # one chat answer


class _StopAtLineEnd(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0][self.prompt_length:])
        done = "\n" in text.lstrip()
        return torch.full((input_ids.shape[0],), done, device=input_ids.device)


def encode_chat(tokenizer, messages):
    """Return the token IDs of a chat, ready for the model's next turn."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def make_generator(
    model, tokenizer, sample, max_new_tokens=MAX_NEW_TOKENS, stop_at_line_end=True
):
    """Return a function that turns token IDs into the model's new token IDs.

    sample=False always picks the most likely token (used for evaluation).
    The default limits are those of one agent turn.
    """
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    # Qwen's own defaults (temperature, top-k, top-p, repetition penalty) are all
    # switched off. Otherwise the sampling probabilities would differ from the
    # token probabilities that training recomputes.
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        **({"temperature": 1.0, "top_k": 0, "top_p": 1.0} if sample else {}),
        repetition_penalty=1.0,
        eos_token_id=end_of_turn,
        pad_token_id=end_of_turn,
    )

    @torch.no_grad()
    def generate(token_ids):
        inputs = torch.tensor([token_ids], device=model.device)
        stopping = StoppingCriteriaList()
        if stop_at_line_end:
            stopping.append(_StopAtLineEnd(tokenizer, len(token_ids)))
        output = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            generation_config=config,
            stopping_criteria=stopping,
        )
        return output[0][len(token_ids):].tolist()

    return generate


def ask(model, tokenizer, question):
    generate = make_generator(
        model, tokenizer, sample=False,
        max_new_tokens=MAX_NEW_TOKENS_CHAT, stop_at_line_end=False,
    )
    messages = [{"role": "user", "content": question}]
    new_tokens = generate(encode_chat(tokenizer, messages))
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    model, tokenizer = load_model()

    print("Type a question. Press Enter on an empty line to quit.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except EOFError:
            break
        if not question:
            break
        print("Answer:", ask(model, tokenizer, question))
