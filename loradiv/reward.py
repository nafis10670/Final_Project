"""Reward-model scoring, win rate against the reference, and pass rate (CLAUDE.md Section 5.4; D7).

The reward model is a sequence classifier with one output. Its transformer body runs in bf16; the final
linear head runs in fp32 on the last hidden state, so rewards are not rounded to bf16 (D7).
"""

import numpy as np
import torch


def format_for_reward(tokenizer, prompt, response):
    """Token IDs of (user prompt, assistant response) in the reward model's own chat template.

    The reward model sees the plain prompt text, not the policy's template or system message.
    A duplicated BOS token (template BOS plus tokenizer BOS) is removed, as the Skywork model card advises.
    """
    conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    text = tokenizer.apply_chat_template(conv, tokenize=False)
    if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
        text = text[len(tokenizer.bos_token):]
    return tokenizer(text, add_special_tokens=True)["input_ids"]


@torch.no_grad()
def score_token_ids(model, token_id_lists, pad_id, batch_size=8):
    """Reward for each token sequence: fp32 head applied to the last real token's final hidden state.

    Sequences are right-padded. `model` is a *ForSequenceClassification model with a `score` head.
    """
    device = next(model.parameters()).device
    head_w = model.score.weight.float()
    head_b = model.score.bias.float() if getattr(model.score, "bias", None) is not None else None
    rewards = []
    for start in range(0, len(token_id_lists), batch_size):
        batch = token_id_lists[start:start + batch_size]
        max_len = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, s in enumerate(batch):
            input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, :len(s)] = 1
        # base_model is the transformer without the head; its last_hidden_state is after the final norm.
        hidden = model.base_model(input_ids=input_ids.to(device),
                                  attention_mask=attention_mask.to(device)).last_hidden_state
        last = attention_mask.sum(dim=1).to(device) - 1
        h = hidden[torch.arange(len(batch), device=device), last].float()
        out = h @ head_w.T
        if head_b is not None:
            out = out + head_b
        rewards.extend(out[:, 0].cpu().tolist())
    return np.array(rewards, dtype=np.float64)


def win_rate(policy_rewards, reference_rewards, tie_value=0.5):
    """Win rate of one prompt's policy samples against its reference samples, over all pairs (D7).

    A pair scores 1 if the policy reward is higher, tie_value if equal, 0 if lower.
    Returns (win rate, tie rate).
    """
    p = np.asarray(policy_rewards, dtype=np.float64)[:, None]
    r = np.asarray(reference_rewards, dtype=np.float64)[None, :]
    wins = (p > r).astype(np.float64)
    ties = (p == r).astype(np.float64)
    return float(np.mean(wins + tie_value * ties)), float(np.mean(ties))


def pass_threshold(reference_rewards):
    """tau(x): the median reward of the reference model's samples for one prompt (frozen at step 0)."""
    return float(np.median(reference_rewards))


def pass_rate(rewards, tau):
    """Fraction of samples with reward >= tau."""
    return float(np.mean(np.asarray(rewards) >= tau))
