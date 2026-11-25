# Matched-KL test with long-context embeddings: gte (Qwen2.5-0.5B-Instruct)

Embedding model key gte; delta_gte = 0.0075 (20% of the full fine-tuning drop 0.0377, fixed in phase 1 from step 0 and the full fine-tuning runs only). Step-0 mean 0.2610 (cosine_distance_v1: 0.3851, drop 0.0767). 10000 hierarchical bootstrap resamples, shared prompt draws, 0.9 interval. Responses longer than the model's max_seq_length in the compared runs: 0 (step 0: 0).

## cosine_distance_gte on the KL axis, next to cosine_distance_v1

| comparison | arm | reference | D | 90% interval | verdict | min margin, % of drop | D v1 | interval v1 |
|---|---|---|---|---|---|---|---|---|
| main | r1 | full | +0.0019 | [+0.0002, +0.0035] | H0 supported (equivalent) | 9.2% | +0.0039 | [+0.0011, +0.0066] |
| main | r4 | full | +0.0037 | [+0.0007, +0.0067] | H0 supported (equivalent) | 17.8% | +0.0058 | [+0.0009, +0.0109] |
| main | r16 | full | +0.0025 | [+0.0006, +0.0042] | H0 supported (equivalent) | 11.2% | +0.0040 | [+0.0004, +0.0074] |
| main | r64 | full | +0.0035 | [+0.0018, +0.0050] | H0 supported (equivalent) | 13.3% | +0.0067 | [+0.0034, +0.0098] |
| a2 | r16attn | full | +0.0033 | [+0.0016, +0.0049] | H0 supported (equivalent) | 13.1% | +0.0066 | [+0.0037, +0.0092] |
| a2 | r16mlp | full | +0.0030 | [+0.0010, +0.0050] | H0 supported (equivalent) | 13.2% | +0.0050 | [+0.0018, +0.0082] |
| a2_vs_r16 | r16attn | r16 | +0.0018 | [+0.0003, +0.0034] | H0 supported (equivalent) | 8.9% | +0.0032 | [+0.0004, +0.0062] |
| a2_vs_r16 | r16mlp | r16 | +0.0002 | [-0.0018, +0.0022] | H0 supported (equivalent) | 5.9% | -0.0000 | [-0.0035, +0.0036] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.0007 | [-0.0037, +0.0027] | H0 supported (equivalent) | 9.7% | -0.0021 | [-0.0075, +0.0036] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -0.0001 | [-0.0035, +0.0034] | H0 supported (equivalent) | 9.2% | +0.0005 | [-0.0055, +0.0063] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0011 | [-0.0035, +0.0013] | H0 supported (equivalent) | 9.3% | -0.0013 | [-0.0058, +0.0031] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.0011 | [-0.0013, +0.0034] | H0 supported (equivalent) | 9.0% | +0.0016 | [-0.0028, +0.0057] |
| a1_frontier | full_b0.05 | full_b0.1 | +0.0045 | [+0.0021, +0.0067] | H0 supported (equivalent) | 17.7% | +0.0092 | [+0.0052, +0.0130] |
| a1_frontier | full_b0.5 | full_b0.1 | -0.0029 | [-0.0056, -0.0001] | H0 supported (equivalent) | 14.8% | -0.0029 | [-0.0077, +0.0021] |

## Exploratory: Vendi on the KL axis, cosine distance on the per-token KL axis

| comparison | arm | axis | metric | D | 90% interval |
|---|---|---|---|---|---|
| main | r1 | kl | vendi_gte | +0.0186 | [+0.0009, +0.0350] |
| main | r1 | kl_per_token | cosine_distance_gte | +0.0020 | [-0.0000, +0.0039] |
| main | r4 | kl | vendi_gte | +0.0365 | [+0.0046, +0.0701] |
| main | r4 | kl_per_token | cosine_distance_gte | +0.0033 | [-0.0001, +0.0068] |
| main | r16 | kl | vendi_gte | +0.0232 | [+0.0038, +0.0406] |
| main | r16 | kl_per_token | cosine_distance_gte | +0.0019 | [-0.0002, +0.0038] |
| main | r64 | kl | vendi_gte | +0.0328 | [+0.0168, +0.0473] |
| main | r64 | kl_per_token | cosine_distance_gte | +0.0026 | [+0.0008, +0.0041] |
| a2 | r16attn | kl | vendi_gte | +0.0328 | [+0.0133, +0.0506] |
| a2 | r16attn | kl_per_token | cosine_distance_gte | +0.0028 | [+0.0008, +0.0046] |
| a2 | r16mlp | kl | vendi_gte | +0.0296 | [+0.0113, +0.0480] |
| a2 | r16mlp | kl_per_token | cosine_distance_gte | +0.0021 | [+0.0002, +0.0039] |
| a2_vs_r16 | r16attn | kl | vendi_gte | +0.0202 | [+0.0050, +0.0361] |
| a2_vs_r16 | r16attn | kl_per_token | cosine_distance_gte | +0.0017 | [+0.0003, +0.0032] |
| a2_vs_r16 | r16mlp | kl | vendi_gte | +0.0017 | [-0.0174, +0.0215] |
| a2_vs_r16 | r16mlp | kl_per_token | cosine_distance_gte | +0.0001 | [-0.0018, +0.0020] |
| a1_b0.05 | r64_b0.05 | kl | vendi_gte | -0.0044 | [-0.0355, +0.0308] |
| a1_b0.05 | r64_b0.05 | kl_per_token | cosine_distance_gte | -0.0017 | [-0.0050, +0.0018] |
| a1_b0.05 | r4_b0.05 | kl | vendi_gte | -0.0003 | [-0.0350, +0.0356] |
| a1_b0.05 | r4_b0.05 | kl_per_token | cosine_distance_gte | -0.0001 | [-0.0037, +0.0036] |
| a1_b0.5 | r64_b0.5 | kl | vendi_gte | -0.0093 | [-0.0323, +0.0134] |
| a1_b0.5 | r64_b0.5 | kl_per_token | cosine_distance_gte | -0.0013 | [-0.0038, +0.0008] |
| a1_b0.5 | r4_b0.5 | kl | vendi_gte | +0.0109 | [-0.0131, +0.0338] |
| a1_b0.5 | r4_b0.5 | kl_per_token | cosine_distance_gte | +0.0009 | [-0.0016, +0.0032] |
| a1_frontier | full_b0.05 | kl | vendi_gte | +0.0431 | [+0.0210, +0.0642] |
| a1_frontier | full_b0.05 | kl_per_token | cosine_distance_gte | +0.0042 | [+0.0019, +0.0064] |
| a1_frontier | full_b0.5 | kl | vendi_gte | -0.0279 | [-0.0552, -0.0001] |
| a1_frontier | full_b0.5 | kl_per_token | cosine_distance_gte | -0.0025 | [-0.0052, +0.0005] |
