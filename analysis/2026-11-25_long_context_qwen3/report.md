# Matched-KL test with long-context embeddings: qwen3 (Qwen2.5-0.5B-Instruct)

Embedding model key qwen3; delta_qwen3 = 0.0125 (20% of the full fine-tuning drop 0.0627, fixed in phase 1 from step 0 and the full fine-tuning runs only). Step-0 mean 0.3888 (cosine_distance_v1: 0.3851, drop 0.0767). 10000 hierarchical bootstrap resamples, shared prompt draws, 0.9 interval. Responses longer than the model's max_seq_length in the compared runs: 0 (step 0: 0).

## cosine_distance_qwen3 on the KL axis, next to cosine_distance_v1

| comparison | arm | reference | D | 90% interval | verdict | min margin, % of drop | D v1 | interval v1 |
|---|---|---|---|---|---|---|---|---|
| main | r1 | full | +0.0033 | [+0.0012, +0.0053] | H0 supported (equivalent) | 8.4% | +0.0039 | [+0.0011, +0.0066] |
| main | r4 | full | +0.0064 | [+0.0019, +0.0112] | H0 supported (equivalent) | 17.8% | +0.0058 | [+0.0009, +0.0109] |
| main | r16 | full | +0.0026 | [-0.0004, +0.0055] | H0 supported (equivalent) | 8.8% | +0.0040 | [+0.0004, +0.0074] |
| main | r64 | full | +0.0055 | [+0.0031, +0.0077] | H0 supported (equivalent) | 12.2% | +0.0067 | [+0.0034, +0.0098] |
| a2 | r16attn | full | +0.0047 | [+0.0013, +0.0079] | H0 supported (equivalent) | 12.5% | +0.0066 | [+0.0037, +0.0092] |
| a2 | r16mlp | full | +0.0044 | [+0.0020, +0.0067] | H0 supported (equivalent) | 10.6% | +0.0050 | [+0.0018, +0.0082] |
| a2_vs_r16 | r16attn | r16 | +0.0032 | [+0.0003, +0.0062] | H0 supported (equivalent) | 9.9% | +0.0032 | [+0.0004, +0.0062] |
| a2_vs_r16 | r16mlp | r16 | +0.0014 | [-0.0015, +0.0045] | H0 supported (equivalent) | 7.3% | -0.0000 | [-0.0035, +0.0036] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.0038 | [-0.0082, +0.0009] | H0 supported (equivalent) | 13.1% | -0.0021 | [-0.0075, +0.0036] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -0.0014 | [-0.0060, +0.0031] | H0 supported (equivalent) | 9.6% | +0.0005 | [-0.0055, +0.0063] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0003 | [-0.0040, +0.0030] | H0 supported (equivalent) | 6.3% | -0.0013 | [-0.0058, +0.0031] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.0017 | [-0.0022, +0.0051] | H0 supported (equivalent) | 8.2% | +0.0016 | [-0.0028, +0.0057] |
| a1_frontier | full_b0.05 | full_b0.1 | +0.0055 | [+0.0016, +0.0093] | H0 supported (equivalent) | 14.9% | +0.0092 | [+0.0052, +0.0130] |
| a1_frontier | full_b0.5 | full_b0.1 | -0.0045 | [-0.0084, -0.0004] | H0 supported (equivalent) | 13.4% | -0.0029 | [-0.0077, +0.0021] |

## Exploratory: Vendi on the KL axis, cosine distance on the per-token KL axis

| comparison | arm | axis | metric | D | 90% interval |
|---|---|---|---|---|---|
| main | r1 | kl | vendi_qwen3 | +0.0399 | [+0.0129, +0.0650] |
| main | r1 | kl_per_token | cosine_distance_qwen3 | +0.0035 | [+0.0009, +0.0060] |
| main | r4 | kl | vendi_qwen3 | +0.0765 | [+0.0170, +0.1399] |
| main | r4 | kl_per_token | cosine_distance_qwen3 | +0.0061 | [+0.0008, +0.0116] |
| main | r16 | kl | vendi_qwen3 | +0.0290 | [-0.0057, +0.0621] |
| main | r16 | kl_per_token | cosine_distance_qwen3 | +0.0018 | [-0.0013, +0.0047] |
| main | r64 | kl | vendi_qwen3 | +0.0610 | [+0.0311, +0.0882] |
| main | r64 | kl_per_token | cosine_distance_qwen3 | +0.0040 | [+0.0014, +0.0063] |
| a2 | r16attn | kl | vendi_qwen3 | +0.0505 | [+0.0037, +0.0922] |
| a2 | r16attn | kl_per_token | cosine_distance_qwen3 | +0.0039 | [+0.0000, +0.0073] |
| a2 | r16mlp | kl | vendi_qwen3 | +0.0500 | [+0.0233, +0.0753] |
| a2 | r16mlp | kl_per_token | cosine_distance_qwen3 | +0.0031 | [+0.0008, +0.0053] |
| a2_vs_r16 | r16attn | kl | vendi_qwen3 | +0.0388 | [+0.0053, +0.0749] |
| a2_vs_r16 | r16attn | kl_per_token | cosine_distance_qwen3 | +0.0030 | [+0.0002, +0.0058] |
| a2_vs_r16 | r16mlp | kl | vendi_qwen3 | +0.0171 | [-0.0152, +0.0507] |
| a2_vs_r16 | r16mlp | kl_per_token | cosine_distance_qwen3 | +0.0012 | [-0.0015, +0.0040] |
| a1_b0.05 | r64_b0.05 | kl | vendi_qwen3 | -0.0451 | [-0.0984, +0.0099] |
| a1_b0.05 | r64_b0.05 | kl_per_token | cosine_distance_qwen3 | -0.0056 | [-0.0106, -0.0007] |
| a1_b0.05 | r4_b0.05 | kl | vendi_qwen3 | -0.0187 | [-0.0749, +0.0355] |
| a1_b0.05 | r4_b0.05 | kl_per_token | cosine_distance_qwen3 | -0.0014 | [-0.0070, +0.0043] |
| a1_b0.5 | r64_b0.5 | kl | vendi_qwen3 | -0.0019 | [-0.0427, +0.0376] |
| a1_b0.5 | r64_b0.5 | kl_per_token | cosine_distance_qwen3 | -0.0009 | [-0.0045, +0.0023] |
| a1_b0.5 | r4_b0.5 | kl | vendi_qwen3 | +0.0228 | [-0.0219, +0.0634] |
| a1_b0.5 | r4_b0.5 | kl_per_token | cosine_distance_qwen3 | +0.0012 | [-0.0027, +0.0047] |
| a1_frontier | full_b0.05 | kl | vendi_qwen3 | +0.0590 | [+0.0118, +0.1069] |
| a1_frontier | full_b0.05 | kl_per_token | cosine_distance_qwen3 | +0.0052 | [+0.0017, +0.0087] |
| a1_frontier | full_b0.5 | kl | vendi_qwen3 | -0.0513 | [-0.0995, +0.0002] |
| a1_frontier | full_b0.5 | kl_per_token | cosine_distance_qwen3 | -0.0037 | [-0.0075, +0.0006] |
