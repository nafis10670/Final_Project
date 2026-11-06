# Length-confound check (L1 to L3; exploratory)

Bootstrap for L1 and L2: 10000 hierarchical resamples, prompts drawn shared, 90% intervals, 50 grid points. L3b: 1000 prompt resamples.

## L1. Length and truncation at matched sequence KL

| comparison | arm | reference | metric | D | interval | ref_mean | grid_max |
|---|---|---|---|---|---|---|---|
| main | r1 | full | mean_n_tokens | +0.614 | [-7.7, +8.8] | 405.850 | 7.00 |
| main | r1 | full | truncation_rate | -0.003 | [-0.010, +0.003] | 0.094 | 7.00 |
| main | r4 | full | mean_n_tokens | +8.761 | [+1.8, +15.9] | 405.850 | 7.00 |
| main | r4 | full | truncation_rate | +0.006 | [+0.000, +0.012] | 0.094 | 7.00 |
| main | r16 | full | mean_n_tokens | +4.954 | [-0.2, +10.4] | 405.850 | 7.00 |
| main | r16 | full | truncation_rate | +0.004 | [-0.001, +0.009] | 0.094 | 7.00 |
| main | r64 | full | mean_n_tokens | +5.575 | [+0.0, +11.5] | 405.850 | 7.00 |
| main | r64 | full | truncation_rate | +0.005 | [-0.002, +0.012] | 0.094 | 7.00 |
| a2 | r16attn | full | mean_n_tokens | -0.301 | [-5.5, +5.1] | 405.850 | 7.00 |
| a2 | r16attn | full | truncation_rate | +0.002 | [-0.004, +0.009] | 0.094 | 7.00 |
| a2 | r16mlp | full | mean_n_tokens | +8.574 | [+2.1, +15.2] | 405.850 | 7.00 |
| a2 | r16mlp | full | truncation_rate | +0.006 | [+0.001, +0.012] | 0.094 | 7.00 |
| a2_vs_r16 | r16attn | r16 | mean_n_tokens | -2.384 | [-10.1, +5.3] | 423.470 | 12.27 |
| a2_vs_r16 | r16attn | r16 | truncation_rate | -0.000 | [-0.007, +0.008] | 0.106 | 12.27 |
| a2_vs_r16 | r16mlp | r16 | mean_n_tokens | +4.464 | [-1.6, +10.2] | 417.917 | 9.93 |
| a2_vs_r16 | r16mlp | r16 | truncation_rate | +0.005 | [-0.001, +0.010] | 0.102 | 9.93 |
| a1_b0.05 | r64_b0.05 | full_b0.05 | mean_n_tokens | -3.856 | [-10.0, +4.0] | 444.907 | 22.38 |
| a1_b0.05 | r64_b0.05 | full_b0.05 | truncation_rate | -0.007 | [-0.014, +0.001] | 0.114 | 22.38 |
| a1_b0.05 | r4_b0.05 | full_b0.05 | mean_n_tokens | -0.743 | [-10.9, +7.7] | 450.254 | 29.75 |
| a1_b0.05 | r4_b0.05 | full_b0.05 | truncation_rate | +0.000 | [-0.010, +0.009] | 0.117 | 29.75 |
| a1_b0.5 | r64_b0.5 | full_b0.5 | mean_n_tokens | -0.114 | [-3.5, +3.6] | 365.483 | 0.27 |
| a1_b0.5 | r64_b0.5 | full_b0.5 | truncation_rate | +0.002 | [-0.003, +0.006] | 0.083 | 0.27 |
| a1_b0.5 | r4_b0.5 | full_b0.5 | mean_n_tokens | -1.930 | [-5.8, +1.9] | 365.483 | 0.27 |
| a1_b0.5 | r4_b0.5 | full_b0.5 | truncation_rate | -0.001 | [-0.005, +0.003] | 0.083 | 0.27 |
| a1_frontier | full_b0.05 | full_b0.1 | mean_n_tokens | -4.403 | [-22.5, +14.2] | 405.850 | 7.00 |
| a1_frontier | full_b0.05 | full_b0.1 | truncation_rate | -0.005 | [-0.022, +0.012] | 0.094 | 7.00 |
| a1_frontier | full_b0.5 | full_b0.1 | mean_n_tokens | +9.527 | [+5.0, +13.7] | 355.956 | 0.27 |
| a1_frontier | full_b0.5 | full_b0.1 | truncation_rate | +0.004 | [-0.003, +0.010] | 0.079 | 0.27 |

## L2. Diversity at matched per-token KL, next to the sequence-KL result

| comparison | arm | metric | D | interval | grid_max | D_seq | interval_seq | verdict |
|---|---|---|---|---|---|---|---|---|
| main | r1 | cosine_distance_v1 | +0.0041 | [+0.0006, +0.0076] | 0.0227 | +0.0039 | [+0.0011, +0.0066] | H0 supported (equivalent) |
| main | r1 | ead_v1 | +0.0008 | [-0.0007, +0.0024] | 0.0227 | +0.0008 | [-0.0008, +0.0024] |  |
| main | r4 | cosine_distance_v1 | +0.0051 | [-0.0009, +0.0110] | 0.0227 | +0.0058 | [+0.0009, +0.0109] | H0 supported (equivalent) |
| main | r4 | ead_v1 | +0.0007 | [-0.0012, +0.0024] | 0.0227 | +0.0006 | [-0.0014, +0.0025] |  |
| main | r16 | cosine_distance_v1 | +0.0028 | [-0.0013, +0.0065] | 0.0227 | +0.0040 | [+0.0004, +0.0074] | H0 supported (equivalent) |
| main | r16 | ead_v1 | +0.0006 | [-0.0015, +0.0028] | 0.0227 | +0.0005 | [-0.0018, +0.0027] |  |
| main | r64 | cosine_distance_v1 | +0.0050 | [+0.0014, +0.0082] | 0.0227 | +0.0067 | [+0.0034, +0.0098] | H0 supported (equivalent) |
| main | r64 | ead_v1 | +0.0006 | [-0.0014, +0.0029] | 0.0227 | +0.0006 | [-0.0017, +0.0029] |  |
| a2 | r16attn | cosine_distance_v1 | +0.0053 | [+0.0022, +0.0081] | 0.0227 | +0.0066 | [+0.0037, +0.0092] | H0 supported (equivalent) |
| a2 | r16attn | ead_v1 | -0.0002 | [-0.0027, +0.0022] | 0.0227 | -0.0003 | [-0.0029, +0.0022] |  |
| a2 | r16mlp | cosine_distance_v1 | +0.0034 | [+0.0003, +0.0063] | 0.0227 | +0.0050 | [+0.0018, +0.0082] | H0 supported (equivalent) |
| a2 | r16mlp | ead_v1 | +0.0005 | [-0.0014, +0.0017] | 0.0227 | +0.0002 | [-0.0018, +0.0016] |  |
| a2_vs_r16 | r16attn | cosine_distance_v1 | +0.0029 | [-0.0000, +0.0058] | 0.0357 | +0.0032 | [+0.0004, +0.0062] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | ead_v1 | +0.0004 | [-0.0011, +0.0016] | 0.0357 | +0.0003 | [-0.0012, +0.0016] |  |
| a2_vs_r16 | r16mlp | cosine_distance_v1 | -0.0001 | [-0.0036, +0.0035] | 0.0302 | -0.0000 | [-0.0035, +0.0036] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | ead_v1 | -0.0001 | [-0.0022, +0.0016] | 0.0302 | -0.0002 | [-0.0023, +0.0017] |  |
| a1_b0.05 | r64_b0.05 | cosine_distance_v1 | -0.0041 | [-0.0100, +0.0017] | 0.0632 | -0.0021 | [-0.0075, +0.0036] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | ead_v1 | -0.0033 | [-0.0053, -0.0015] | 0.0632 | -0.0030 | [-0.0052, -0.0008] |  |
| a1_b0.05 | r4_b0.05 | cosine_distance_v1 | +0.0004 | [-0.0063, +0.0069] | 0.0787 | +0.0005 | [-0.0055, +0.0063] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | ead_v1 | -0.0004 | [-0.0020, +0.0009] | 0.0787 | +0.0000 | [-0.0014, +0.0013] |  |
| a1_b0.5 | r64_b0.5 | cosine_distance_v1 | -0.0017 | [-0.0064, +0.0026] | 0.0010 | -0.0013 | [-0.0058, +0.0031] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | ead_v1 | -0.0007 | [-0.0030, +0.0011] | 0.0010 | -0.0005 | [-0.0030, +0.0014] |  |
| a1_b0.5 | r4_b0.5 | cosine_distance_v1 | +0.0009 | [-0.0039, +0.0053] | 0.0010 | +0.0016 | [-0.0028, +0.0057] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | ead_v1 | +0.0004 | [-0.0011, +0.0022] | 0.0010 | +0.0004 | [-0.0012, +0.0020] |  |
| a1_frontier | full_b0.05 | cosine_distance_v1 | +0.0087 | [+0.0048, +0.0125] | 0.0227 | +0.0092 | [+0.0052, +0.0130] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | ead_v1 | +0.0002 | [-0.0031, +0.0037] | 0.0227 | +0.0002 | [-0.0032, +0.0037] |  |
| a1_frontier | full_b0.5 | cosine_distance_v1 | -0.0018 | [-0.0068, +0.0036] | 0.0010 | -0.0029 | [-0.0077, +0.0021] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | ead_v1 | +0.0011 | [-0.0013, +0.0042] | 0.0010 | +0.0010 | [-0.0014, +0.0043] |  |

## L3a. Spearman correlation across prompts: diversity against mean length

| arm | step | metric | n_runs | rho_mean | rho_min | rho_max |
|---|---|---|---|---|---|---|
| reference model | 0 | cosine_distance_v1 | 1 | -0.319 | +nan | +nan |
| reference model | 0 | ead_v1 | 1 | +0.462 | +nan | +nan |
| full | final | cosine_distance_v1 | 3 | -0.224 | -0.250 | -0.207 |
| full | final | ead_v1 | 3 | +0.569 | +0.555 | +0.579 |
| r1 | final | cosine_distance_v1 | 3 | -0.209 | -0.256 | -0.182 |
| r1 | final | ead_v1 | 3 | +0.621 | +0.604 | +0.632 |
| r4 | final | cosine_distance_v1 | 3 | -0.235 | -0.247 | -0.209 |
| r4 | final | ead_v1 | 3 | +0.641 | +0.632 | +0.650 |
| r16 | final | cosine_distance_v1 | 3 | -0.248 | -0.307 | -0.214 |
| r16 | final | ead_v1 | 3 | +0.615 | +0.601 | +0.634 |
| r64 | final | cosine_distance_v1 | 3 | -0.233 | -0.272 | -0.189 |
| r64 | final | ead_v1 | 3 | +0.604 | +0.587 | +0.620 |
| r16attn | final | cosine_distance_v1 | 3 | -0.230 | -0.247 | -0.218 |
| r16attn | final | ead_v1 | 3 | +0.645 | +0.606 | +0.681 |
| r16mlp | final | cosine_distance_v1 | 3 | -0.221 | -0.237 | -0.206 |
| r16mlp | final | ead_v1 | 3 | +0.595 | +0.570 | +0.632 |
| full_b0.05 | final | cosine_distance_v1 | 3 | -0.161 | -0.206 | -0.135 |
| full_b0.05 | final | ead_v1 | 3 | +0.632 | +0.612 | +0.643 |
| r64_b0.05 | final | cosine_distance_v1 | 3 | -0.179 | -0.200 | -0.152 |
| r64_b0.05 | final | ead_v1 | 3 | +0.614 | +0.583 | +0.647 |
| r4_b0.05 | final | cosine_distance_v1 | 3 | -0.179 | -0.191 | -0.164 |
| r4_b0.05 | final | ead_v1 | 3 | +0.653 | +0.645 | +0.658 |
| full_b0.5 | final | cosine_distance_v1 | 3 | -0.320 | -0.328 | -0.304 |
| full_b0.5 | final | ead_v1 | 3 | +0.501 | +0.492 | +0.510 |
| r64_b0.5 | final | cosine_distance_v1 | 3 | -0.301 | -0.325 | -0.268 |
| r64_b0.5 | final | ead_v1 | 3 | +0.540 | +0.488 | +0.584 |
| r4_b0.5 | final | cosine_distance_v1 | 3 | -0.305 | -0.343 | -0.256 |
| r4_b0.5 | final | ead_v1 | 3 | +0.520 | +0.480 | +0.566 |

## L3b. Within-prompt slope of diversity on length at fixed KL

| arm | metric | b_len_per_100_tokens | interval | b_kl_per_nat | within_prompt_corr_len_kl |
|---|---|---|---|---|---|
| full | cosine_distance_v1 | -0.02042 | [-0.02720, -0.01370] | -0.00624 | +0.645 |
| full | ead_v1 | +0.00879 | [+0.00770, +0.00992] | -0.00100 | +0.645 |
| r1 | cosine_distance_v1 | -0.02124 | [-0.02828, -0.01427] | -0.00425 | +0.708 |
| r1 | ead_v1 | +0.00878 | [+0.00754, +0.01012] | -0.00052 | +0.708 |
| r4 | cosine_distance_v1 | -0.01797 | [-0.02520, -0.01168] | -0.00210 | +0.719 |
| r4 | ead_v1 | +0.00706 | [+0.00603, +0.00815] | +0.00012 | +0.719 |
| r16 | cosine_distance_v1 | -0.01969 | [-0.02603, -0.01352] | -0.00301 | +0.694 |
| r16 | ead_v1 | +0.00785 | [+0.00670, +0.00907] | -0.00027 | +0.694 |
| r64 | cosine_distance_v1 | -0.01825 | [-0.02488, -0.01126] | -0.00310 | +0.690 |
| r64 | ead_v1 | +0.00736 | [+0.00621, +0.00863] | -0.00024 | +0.690 |
| r16attn | cosine_distance_v1 | -0.01953 | [-0.02567, -0.01335] | -0.00218 | +0.707 |
| r16attn | ead_v1 | +0.00657 | [+0.00525, +0.00783] | +0.00014 | +0.707 |
| r16mlp | cosine_distance_v1 | -0.01748 | [-0.02427, -0.01077] | -0.00366 | +0.696 |
| r16mlp | ead_v1 | +0.00833 | [+0.00699, +0.00964] | -0.00033 | +0.696 |
| full_b0.05 | cosine_distance_v1 | -0.01537 | [-0.02102, -0.01021] | -0.00189 | +0.583 |
| full_b0.05 | ead_v1 | +0.01058 | [+0.00911, +0.01205] | -0.00051 | +0.583 |
| r64_b0.05 | cosine_distance_v1 | -0.01608 | [-0.02300, -0.00980] | -0.00257 | +0.711 |
| r64_b0.05 | ead_v1 | +0.00775 | [+0.00644, +0.00917] | -0.00044 | +0.711 |
| r4_b0.05 | cosine_distance_v1 | -0.01581 | [-0.02249, -0.00997] | -0.00164 | +0.739 |
| r4_b0.05 | ead_v1 | +0.00857 | [+0.00737, +0.00984] | -0.00018 | +0.739 |
| full_b0.5 | cosine_distance_v1 | -0.02070 | [-0.02450, -0.01672] | -0.01801 | +0.180 |
| full_b0.5 | ead_v1 | +0.00787 | [+0.00632, +0.00932] | -0.00188 | +0.180 |
| r64_b0.5 | cosine_distance_v1 | -0.02209 | [-0.02563, -0.01828] | -0.00683 | +0.273 |
| r64_b0.5 | ead_v1 | +0.00873 | [+0.00772, +0.00978] | -0.00077 | +0.273 |
| r4_b0.5 | cosine_distance_v1 | -0.02103 | [-0.02457, -0.01723] | -0.01235 | +0.311 |
| r4_b0.5 | ead_v1 | +0.00917 | [+0.00826, +0.01011] | -0.00080 | +0.311 |

## L3c. Length-implied diversity gap (cosine distance units)

| comparison | arm | reference | D_length_tokens | b_len_reference | implied_gap | range |
|---|---|---|---|---|---|---|
| main | r1 | full | +0.6 | -0.02042 | -0.0001 | [-0.0024, +0.0021] |
| main | r4 | full | +8.8 | -0.02042 | -0.0018 | [-0.0043, -0.0002] |
| main | r16 | full | +5.0 | -0.02042 | -0.0010 | [-0.0028, +0.0001] |
| main | r64 | full | +5.6 | -0.02042 | -0.0011 | [-0.0031, -0.0000] |
| a2 | r16attn | full | -0.3 | -0.02042 | +0.0001 | [-0.0014, +0.0015] |
| a2 | r16mlp | full | +8.6 | -0.02042 | -0.0018 | [-0.0041, -0.0003] |
| a2_vs_r16 | r16attn | r16 | -2.4 | -0.01969 | +0.0005 | [-0.0014, +0.0026] |
| a2_vs_r16 | r16mlp | r16 | +4.5 | -0.01969 | -0.0009 | [-0.0027, +0.0004] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -3.9 | -0.01537 | +0.0006 | [-0.0008, +0.0021] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -0.7 | -0.01537 | +0.0001 | [-0.0016, +0.0023] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.1 | -0.02070 | +0.0000 | [-0.0009, +0.0009] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -1.9 | -0.02070 | +0.0004 | [-0.0005, +0.0014] |
| a1_frontier | full_b0.05 | full_b0.1 | -4.4 | -0.02042 | +0.0009 | [-0.0039, +0.0061] |
| a1_frontier | full_b0.5 | full_b0.1 | +9.5 | -0.02042 | -0.0019 | [-0.0037, -0.0007] |
