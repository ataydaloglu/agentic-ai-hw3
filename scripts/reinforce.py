"""The REINFORCE parts: log-probability of the model's own tokens and the baseline."""

import torch


def assistant_log_prob(model, episode):
    """Sum of log p(token) over the tokens the model generated, with gradients.

    Questions, the system prompt and tool results are excluded (is_assistant False).
    """
    ids = torch.tensor([episode.token_ids], device=model.device)
    logits = model(input_ids=ids).logits[0, :-1]  # position t predicts token t+1
    mask = torch.tensor(episode.is_assistant[1:], device=model.device)
    # Keep only the positions that predict a model token (saves memory).
    log_probs = torch.log_softmax(logits[mask].float(), dim=-1)
    targets = ids[0, 1:][mask]
    return log_probs.gather(1, targets.unsqueeze(1)).sum()


class MovingBaseline:
    """Moving average of the rewards: b <- decay * b + (1 - decay) * R."""

    def __init__(self, decay=0.9):
        self.decay = decay
        self.value = None  # set by the first reward

    def advantage(self, reward):
        """Return reward - baseline, then add the reward to the baseline."""
        if self.value is None:
            self.value = reward
        advantage = reward - self.value
        self.value = self.decay * self.value + (1 - self.decay) * reward
        return advantage
