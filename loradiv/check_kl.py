"""Read-only KL diagnostic for one evaluated checkpoint (smoke-test problem 2, Oct 26).

Prints what is needed to tell estimator noise from a sampling/scoring mismatch:
  - mean log pi(y|x) and mean log pi_ref(y|x) over the samples, and their difference (the KL estimate);
  - the per-sample spread of the log-ratio, its standard error, and the estimate in SE units;
  - which model directory produced the samples and which produced log pi;
  - the sampler-vs-recompute gap, if the samples carry the sampler's own log-probs.

Command line (needs NumPy, so on GAIVI run it on a compute node, not the login node):
    python -m loradiv.check_kl <run dir>/eval/step_<k>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def kl_diagnostic(eval_dir):
    """Summary numbers for one eval directory, as a dict."""
    eval_dir = Path(eval_dir)
    lps = pd.read_parquet(eval_dir / "logprobs.parquet")
    gens = pd.read_parquet(eval_dir / "generations.parquet")
    sampling = json.loads((eval_dir / "sampling_params.json").read_text())
    ratio = (lps["logp_policy"] - lps["logp_ref"]).to_numpy(dtype=np.float64)
    n = ratio.size
    se = ratio.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    out = {
        "eval_dir": str(eval_dir), "n_samples": n, "n_prompts": int(lps["prompt_id"].nunique()),
        "mean_n_tokens": float(lps["n_tokens"].mean()),
        "truncation_rate": float((gens["finish_reason"] == "length").mean()),
        "mean_logp_policy": float(lps["logp_policy"].mean()), "mean_logp_ref": float(lps["logp_ref"].mean()),
        "kl_estimate_over_samples": float(ratio.mean()), "log_ratio_sd": float(ratio.std(ddof=1)) if n > 1 else None,
        "kl_se_over_samples": float(se), "kl_in_se_units": float(ratio.mean() / se) if se > 0 else None,
        "n_negative_log_ratios": int((ratio < 0).sum()),
        "generation_model": sampling.get("model"), "generation_backend": sampling.get("backend"),
        "sampling_settings": {k: sampling.get(k) for k in ("temperature", "top_p", "top_k_disabled",
                                                           "repetition_penalty", "max_new_tokens")},
    }
    sanity = eval_dir / "logprobs_sanity.json"
    if sanity.exists():
        out["sampler_vs_recompute"] = json.loads(sanity.read_text())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval_dirs", nargs="+")
    args = parser.parse_args()
    for d in args.eval_dirs:
        print(json.dumps(kl_diagnostic(d), indent=2))


if __name__ == "__main__":
    main()
