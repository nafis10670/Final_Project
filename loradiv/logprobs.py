"""Teacher-forced log-probabilities and the Monte Carlo KL estimator (CLAUDE.md Section 5.4).

For prompt x with samples y_1..y_M drawn from the policy pi:

    KL_hat(x) = (1/M) * sum_i [ log pi(y_i|x) - log pi_ref(y_i|x) ]

where log pi(y|x) sums the log-probs of the response tokens only (prompt tokens are masked out),
including the EOS token if one was generated.
"""

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def response_token_logprobs(model, prompt_ids, response_ids, batch_size=8):
    """Per-token log-probs of each response under `model`, computed by teacher forcing.

    prompt_ids, response_ids: lists of token-ID sequences, exactly as returned by generation.
        Never re-tokenize decoded text. A response must include its EOS token if one was
        generated, and must contain no padding.
    Returns a list of float32 numpy arrays; entry i has len(response_ids[i]) values.

    The forward pass runs in the model's own dtype (bf16 in real runs). The log_softmax runs in fp32.
    Sequences are right-padded, so padding never affects the real positions under causal attention.
    """
    if len(prompt_ids) != len(response_ids):
        raise ValueError("prompt_ids and response_ids must have the same length")
    device = next(model.parameters()).device
    results = []

    for start in range(0, len(prompt_ids), batch_size):
        p_batch = [list(p) for p in prompt_ids[start:start + batch_size]]
        r_batch = [list(r) for r in response_ids[start:start + batch_size]]
        if any(len(p) == 0 for p in p_batch):
            raise ValueError("empty prompt: the first response token would have no logits to predict it")

        # Right-pad prompt + response into one batch. The pad value is irrelevant because it is masked.
        seqs = [p + r for p, r in zip(p_batch, r_batch)]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, :len(s)] = 1

        logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits

        for i, (p, r) in enumerate(zip(p_batch, r_batch)):
            n_p, n_r = len(p), len(r)
            # The logits at position t predict the token at position t + 1.
            # Response token j sits at position n_p + j, so it is predicted by position n_p + j - 1.
            step_logits = logits[i, n_p - 1:n_p + n_r - 1].float()
            logp = torch.log_softmax(step_logits, dim=-1)
            targets = torch.tensor(r, dtype=torch.long, device=device)
            token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
            results.append(token_logp.cpu().numpy().astype(np.float32))

    return results


def sequence_logprobs(token_logprobs):
    """Sum each response's per-token log-probs (in float64) to get log pi(y|x)."""
    return np.array([np.sum(lp, dtype=np.float64) for lp in token_logprobs])


def kl_table(prompt_ids, seq_logp_policy, seq_logp_ref, n_tokens):
    """Per-prompt KL estimates from per-sample sequence log-probs.

    All inputs have one entry per sample. Returns a DataFrame with one row per prompt:
      kl            KL_hat(x) = mean over samples of [log pi(y|x) - log pi_ref(y|x)]  (main control variable)
      kl_per_token  sum over samples of the log-ratio / sum over samples of response length
                    (diagnostic only; kept separate from kl)
      n_samples, mean_n_tokens
    A per-prompt KL_hat can be negative by chance; it is unbiased, so it is not clipped.
    """
    df = pd.DataFrame({
        "prompt_id": np.asarray(prompt_ids),
        "log_ratio": np.asarray(seq_logp_policy, dtype=np.float64) - np.asarray(seq_logp_ref, dtype=np.float64),
        "n_tokens": np.asarray(n_tokens, dtype=np.int64),
    })
    grouped = df.groupby("prompt_id", sort=True)
    out = pd.DataFrame({
        "kl": grouped["log_ratio"].mean(),
        "log_ratio_sum": grouped["log_ratio"].sum(),
        "token_sum": grouped["n_tokens"].sum(),
        "n_samples": grouped.size(),
        "mean_n_tokens": grouped["n_tokens"].mean(),
    })
    out["kl_per_token"] = np.where(out["token_sum"] > 0, out["log_ratio_sum"] / out["token_sum"].clip(lower=1), np.nan)
    return out.drop(columns=["log_ratio_sum", "token_sum"]).reset_index()
