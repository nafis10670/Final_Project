# Length-confound check (L1 to L3; exploratory)

Bootstrap for L1 and L2: 10000 hierarchical resamples, prompts drawn shared, 90% intervals, 50 grid points. L3b: 1000 prompt resamples.

## L1. Length and truncation at matched sequence KL

| comparison | arm | reference | metric | D | interval | ref_mean | grid_max |
|---|---|---|---|---|---|---|---|
| main | r1 | full | mean_n_tokens | +2.739 | [-6.6, +11.6] | 373.200 | 17.01 |
| main | r1 | full | truncation_rate | +0.003 | [-0.004, +0.010] | 0.059 | 17.01 |
| main | r4 | full | mean_n_tokens | -3.680 | [-11.2, +4.0] | 368.944 | 13.03 |
| main | r4 | full | truncation_rate | -0.003 | [-0.008, +0.002] | 0.059 | 13.03 |
| main | r16 | full | mean_n_tokens | -5.290 | [-13.4, +4.2] | 359.172 | 9.00 |
| main | r16 | full | truncation_rate | -0.005 | [-0.010, -0.001] | 0.057 | 9.00 |
| main | r64 | full | mean_n_tokens | -6.017 | [-13.5, +2.6] | 352.971 | 7.57 |
| main | r64 | full | truncation_rate | -0.007 | [-0.013, -0.003] | 0.055 | 7.57 |
| a2 | r16attn | full | mean_n_tokens | -1.522 | [-8.0, +5.3] | 369.287 | 13.38 |
| a2 | r16attn | full | truncation_rate | -0.005 | [-0.010, -0.000] | 0.059 | 13.38 |
| a2 | r16mlp | full | mean_n_tokens | -4.056 | [-12.3, +5.5] | 353.700 | 7.73 |
| a2 | r16mlp | full | truncation_rate | -0.006 | [-0.011, -0.002] | 0.055 | 7.73 |
| a2_vs_r16 | r16attn | r16 | mean_n_tokens | +2.959 | [-2.8, +8.1] | 353.882 | 9.00 |
| a2_vs_r16 | r16attn | r16 | truncation_rate | -0.001 | [-0.004, +0.002] | 0.051 | 9.00 |
| a2_vs_r16 | r16mlp | r16 | mean_n_tokens | -0.467 | [-4.6, +3.2] | 350.110 | 7.73 |
| a2_vs_r16 | r16mlp | r16 | truncation_rate | -0.001 | [-0.004, +0.002] | 0.050 | 7.73 |
| a1_b0.05 | r4_b0.05 | full_b0.05 | mean_n_tokens | +11.796 | [+2.8, +20.4] | 385.105 | 30.87 |
| a1_b0.05 | r4_b0.05 | full_b0.05 | truncation_rate | +0.012 | [+0.005, +0.020] | 0.057 | 30.87 |
| a1_b0.05 | r64_b0.05 | full_b0.05 | mean_n_tokens | +3.114 | [-9.1, +14.4] | 385.105 | 30.87 |
| a1_b0.05 | r64_b0.05 | full_b0.05 | truncation_rate | -0.001 | [-0.006, +0.004] | 0.057 | 30.87 |
| a1_b0.5 | r4_b0.5 | full_b0.5 | mean_n_tokens | -1.030 | [-4.0, +1.9] | 298.825 | 0.43 |
| a1_b0.5 | r4_b0.5 | full_b0.5 | truncation_rate | +0.000 | [-0.003, +0.003] | 0.036 | 0.43 |
| a1_b0.5 | r64_b0.5 | full_b0.5 | mean_n_tokens | -2.557 | [-5.7, +0.9] | 295.660 | 0.30 |
| a1_b0.5 | r64_b0.5 | full_b0.5 | truncation_rate | -0.002 | [-0.004, +0.001] | 0.036 | 0.30 |
| a1_frontier | full_b0.05 | full_b0.1 | mean_n_tokens | -1.914 | [-16.2, +10.8] | 374.324 | 17.84 |
| a1_frontier | full_b0.05 | full_b0.1 | truncation_rate | -0.004 | [-0.010, +0.003] | 0.059 | 17.84 |
| a1_frontier | full_b0.5 | full_b0.1 | mean_n_tokens | +5.335 | [+2.3, +8.3] | 299.548 | 0.83 |
| a1_frontier | full_b0.5 | full_b0.1 | truncation_rate | -0.002 | [-0.005, +0.002] | 0.039 | 0.83 |

## L2. Diversity at matched per-token KL, next to the sequence-KL result

| comparison | arm | metric | D | interval | grid_max | D_seq | interval_seq | verdict |
|---|---|---|---|---|---|---|---|---|
| main | r1 | cosine_distance_v1 | +0.0015 | [-0.0022, +0.0052] | 0.0618 | +0.0020 | [-0.0010, +0.0050] | H0 supported (equivalent) |
| main | r1 | ead_v1 | +0.0013 | [-0.0023, +0.0045] | 0.0618 | +0.0037 | [+0.0006, +0.0067] |  |
| main | r4 | cosine_distance_v1 | -0.0031 | [-0.0071, +0.0006] | 0.0512 | -0.0034 | [-0.0062, -0.0008] | H0 supported (equivalent) |
| main | r4 | ead_v1 | +0.0006 | [-0.0021, +0.0036] | 0.0512 | +0.0026 | [-0.0005, +0.0061] |  |
| main | r16 | cosine_distance_v1 | -0.0044 | [-0.0090, -0.0003] | 0.0387 | -0.0051 | [-0.0089, -0.0014] | H0 supported (equivalent) |
| main | r16 | ead_v1 | -0.0001 | [-0.0032, +0.0033] | 0.0387 | -0.0001 | [-0.0034, +0.0037] |  |
| main | r64 | cosine_distance_v1 | -0.0060 | [-0.0111, -0.0018] | 0.0326 | -0.0062 | [-0.0096, -0.0028] | H0 supported (equivalent) |
| main | r64 | ead_v1 | -0.0015 | [-0.0045, +0.0014] | 0.0326 | -0.0016 | [-0.0050, +0.0021] |  |
| a2 | r16attn | cosine_distance_v1 | -0.0013 | [-0.0050, +0.0022] | 0.0519 | -0.0007 | [-0.0036, +0.0021] | H0 supported (equivalent) |
| a2 | r16attn | ead_v1 | +0.0002 | [-0.0027, +0.0033] | 0.0519 | +0.0014 | [-0.0021, +0.0052] |  |
| a2 | r16mlp | cosine_distance_v1 | -0.0067 | [-0.0119, -0.0021] | 0.0348 | -0.0079 | [-0.0119, -0.0039] | H0 supported (equivalent) |
| a2 | r16mlp | ead_v1 | -0.0023 | [-0.0055, +0.0009] | 0.0348 | -0.0022 | [-0.0057, +0.0016] |  |
| a2_vs_r16 | r16attn | cosine_distance_v1 | +0.0023 | [-0.0010, +0.0058] | 0.0387 | +0.0028 | [-0.0007, +0.0063] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | ead_v1 | -0.0000 | [-0.0023, +0.0019] | 0.0387 | -0.0003 | [-0.0025, +0.0018] |  |
| a2_vs_r16 | r16mlp | cosine_distance_v1 | -0.0016 | [-0.0047, +0.0015] | 0.0348 | -0.0023 | [-0.0059, +0.0014] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | ead_v1 | -0.0020 | [-0.0039, -0.0002] | 0.0348 | -0.0014 | [-0.0034, +0.0004] |  |
| a1_b0.05 | r4_b0.05 | cosine_distance_v1 | +0.0085 | [+0.0051, +0.0116] | 0.1231 | +0.0110 | [+0.0055, +0.0160] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | ead_v1 | +0.0126 | [+0.0088, +0.0156] | 0.1231 | +0.0101 | [+0.0048, +0.0149] |  |
| a1_b0.05 | r64_b0.05 | cosine_distance_v1 | -0.0007 | [-0.0036, +0.0020] | 0.1170 | +0.0004 | [-0.0039, +0.0045] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | ead_v1 | +0.0030 | [+0.0006, +0.0052] | 0.1170 | +0.0032 | [+0.0004, +0.0058] |  |
| a1_b0.5 | r4_b0.5 | cosine_distance_v1 | -0.0034 | [-0.0070, -0.0000] | 0.0021 | -0.0026 | [-0.0061, +0.0008] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | ead_v1 | -0.0010 | [-0.0042, +0.0021] | 0.0021 | -0.0008 | [-0.0039, +0.0022] |  |
| a1_b0.5 | r64_b0.5 | cosine_distance_v1 | -0.0017 | [-0.0056, +0.0023] | 0.0015 | -0.0008 | [-0.0045, +0.0029] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | ead_v1 | -0.0019 | [-0.0052, +0.0009] | 0.0015 | -0.0022 | [-0.0052, +0.0008] |  |
| a1_frontier | full_b0.05 | cosine_distance_v1 | +0.0004 | [-0.0035, +0.0048] | 0.0721 | +0.0009 | [-0.0035, +0.0063] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | ead_v1 | -0.0024 | [-0.0064, +0.0010] | 0.0721 | -0.0017 | [-0.0060, +0.0025] |  |
| a1_frontier | full_b0.5 | cosine_distance_v1 | -0.0115 | [-0.0154, -0.0071] | 0.0044 | -0.0110 | [-0.0151, -0.0068] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | ead_v1 | -0.0053 | [-0.0101, -0.0006] | 0.0044 | -0.0056 | [-0.0103, -0.0008] |  |

## L3a. Spearman correlation across prompts: diversity against mean length

| arm | step | metric | n_runs | rho_mean | rho_min | rho_max |
|---|---|---|---|---|---|---|
| reference model | 0 | cosine_distance_v1 | 1 | -0.341 | +nan | +nan |
| reference model | 0 | ead_v1 | 1 | +0.482 | +nan | +nan |
| full | final | cosine_distance_v1 | 3 | -0.207 | -0.238 | -0.148 |
| full | final | ead_v1 | 3 | +0.625 | +0.602 | +0.664 |
| r1 | final | cosine_distance_v1 | 3 | -0.178 | -0.208 | -0.157 |
| r1 | final | ead_v1 | 3 | +0.620 | +0.591 | +0.655 |
| r4 | final | cosine_distance_v1 | 3 | -0.193 | -0.196 | -0.189 |
| r4 | final | ead_v1 | 3 | +0.612 | +0.581 | +0.634 |
| r16 | final | cosine_distance_v1 | 3 | -0.262 | -0.269 | -0.254 |
| r16 | final | ead_v1 | 3 | +0.610 | +0.602 | +0.622 |
| r64 | final | cosine_distance_v1 | 3 | -0.268 | -0.276 | -0.252 |
| r64 | final | ead_v1 | 3 | +0.604 | +0.601 | +0.608 |
| r16attn | final | cosine_distance_v1 | 3 | -0.209 | -0.230 | -0.188 |
| r16attn | final | ead_v1 | 3 | +0.596 | +0.566 | +0.627 |
| r16mlp | final | cosine_distance_v1 | 3 | -0.225 | -0.243 | -0.203 |
| r16mlp | final | ead_v1 | 3 | +0.597 | +0.582 | +0.611 |
| full_b0.05 | final | cosine_distance_v1 | 3 | -0.196 | -0.207 | -0.174 |
| full_b0.05 | final | ead_v1 | 3 | +0.618 | +0.580 | +0.643 |
| r4_b0.05 | final | cosine_distance_v1 | 3 | -0.132 | -0.148 | -0.105 |
| r4_b0.05 | final | ead_v1 | 3 | +0.611 | +0.546 | +0.660 |
| r64_b0.05 | final | cosine_distance_v1 | 3 | -0.173 | -0.196 | -0.132 |
| r64_b0.05 | final | ead_v1 | 3 | +0.596 | +0.564 | +0.658 |
| full_b0.5 | final | cosine_distance_v1 | 3 | -0.332 | -0.335 | -0.329 |
| full_b0.5 | final | ead_v1 | 3 | +0.519 | +0.514 | +0.524 |
| r4_b0.5 | final | cosine_distance_v1 | 3 | -0.333 | -0.356 | -0.313 |
| r4_b0.5 | final | ead_v1 | 3 | +0.531 | +0.521 | +0.541 |
| r64_b0.5 | final | cosine_distance_v1 | 3 | -0.347 | -0.366 | -0.313 |
| r64_b0.5 | final | ead_v1 | 3 | +0.495 | +0.446 | +0.524 |

## L3b. Within-prompt slope of diversity on length at fixed KL

| arm | metric | b_len_per_100_tokens | interval | b_kl_per_nat | within_prompt_corr_len_kl |
|---|---|---|---|---|---|
| full | cosine_distance_v1 | -0.02537 | [-0.03209, -0.01734] | -0.00224 | +0.691 |
| full | ead_v1 | +0.01066 | [+0.00808, +0.01355] | +0.00009 | +0.691 |
| r1 | cosine_distance_v1 | -0.02844 | [-0.03508, -0.02060] | -0.00100 | +0.716 |
| r1 | ead_v1 | +0.00945 | [+0.00707, +0.01208] | +0.00095 | +0.716 |
| r4 | cosine_distance_v1 | -0.02867 | [-0.03608, -0.02002] | -0.00180 | +0.729 |
| r4 | ead_v1 | +0.00963 | [+0.00734, +0.01218] | +0.00092 | +0.729 |
| r16 | cosine_distance_v1 | -0.02737 | [-0.03537, -0.01752] | -0.00321 | +0.727 |
| r16 | ead_v1 | +0.00806 | [+0.00564, +0.01099] | +0.00084 | +0.727 |
| r64 | cosine_distance_v1 | -0.02825 | [-0.03562, -0.01874] | -0.00405 | +0.705 |
| r64 | ead_v1 | +0.00836 | [+0.00615, +0.01094] | +0.00061 | +0.705 |
| r16attn | cosine_distance_v1 | -0.02626 | [-0.03286, -0.01775] | -0.00218 | +0.747 |
| r16attn | ead_v1 | +0.00832 | [+0.00574, +0.01114] | +0.00083 | +0.747 |
| r16mlp | cosine_distance_v1 | -0.02958 | [-0.03749, -0.01927] | -0.00338 | +0.722 |
| r16mlp | ead_v1 | +0.00812 | [+0.00577, +0.01068] | +0.00112 | +0.722 |
| full_b0.05 | cosine_distance_v1 | -0.02673 | [-0.03374, -0.01844] | -0.00176 | +0.673 |
| full_b0.05 | ead_v1 | +0.01196 | [+0.00936, +0.01478] | -0.00021 | +0.673 |
| r4_b0.05 | cosine_distance_v1 | -0.02511 | [-0.02978, -0.01984] | -0.00069 | +0.652 |
| r4_b0.05 | ead_v1 | +0.00882 | [+0.00690, +0.01101] | +0.00033 | +0.652 |
| r64_b0.05 | cosine_distance_v1 | -0.02654 | [-0.03250, -0.01935] | -0.00150 | +0.654 |
| r64_b0.05 | ead_v1 | +0.00915 | [+0.00687, +0.01160] | +0.00018 | +0.654 |
| full_b0.5 | cosine_distance_v1 | -0.02665 | [-0.03272, -0.02026] | -0.01448 | +0.441 |
| full_b0.5 | ead_v1 | +0.01092 | [+0.00905, +0.01303] | +0.00048 | +0.441 |
| r4_b0.5 | cosine_distance_v1 | -0.03001 | [-0.03602, -0.02357] | -0.00916 | +0.312 |
| r4_b0.5 | ead_v1 | +0.01274 | [+0.01100, +0.01488] | +0.00136 | +0.312 |
| r64_b0.5 | cosine_distance_v1 | -0.03046 | [-0.03586, -0.02489] | -0.01148 | +0.250 |
| r64_b0.5 | ead_v1 | +0.01296 | [+0.01135, +0.01484] | -0.00135 | +0.250 |

## L3c. Length-implied diversity gap (cosine distance units)

| comparison | arm | reference | D_length_tokens | b_len_reference | implied_gap | range |
|---|---|---|---|---|---|---|
| main | r1 | full | +2.7 | -0.02537 | -0.0007 | [-0.0037, +0.0021] |
| main | r4 | full | -3.7 | -0.02537 | +0.0009 | [-0.0013, +0.0036] |
| main | r16 | full | -5.3 | -0.02537 | +0.0013 | [-0.0013, +0.0043] |
| main | r64 | full | -6.0 | -0.02537 | +0.0015 | [-0.0008, +0.0043] |
| a2 | r16attn | full | -1.5 | -0.02537 | +0.0004 | [-0.0017, +0.0026] |
| a2 | r16mlp | full | -4.1 | -0.02537 | +0.0010 | [-0.0018, +0.0039] |
| a2_vs_r16 | r16attn | r16 | +3.0 | -0.02737 | -0.0008 | [-0.0029, +0.0010] |
| a2_vs_r16 | r16mlp | r16 | -0.5 | -0.02737 | +0.0001 | [-0.0011, +0.0016] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +11.8 | -0.02673 | -0.0032 | [-0.0069, -0.0005] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +3.1 | -0.02673 | -0.0008 | [-0.0049, +0.0031] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -1.0 | -0.02665 | +0.0003 | [-0.0006, +0.0013] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -2.6 | -0.02665 | +0.0007 | [-0.0003, +0.0019] |
| a1_frontier | full_b0.05 | full_b0.1 | -1.9 | -0.02537 | +0.0005 | [-0.0035, +0.0052] |
| a1_frontier | full_b0.5 | full_b0.1 | +5.3 | -0.02537 | -0.0014 | [-0.0027, -0.0004] |
