# Equal-step against matched-KL comparison (Qwen2.5-0.5B-Instruct)

Primary metric cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, one shared prompt draw per resample). Equal-step verdicts are exploratory: they show what a step-matched study would conclude. The primary test is the matched-KL one.

## cosine_distance_v1: equal step (at the final checkpoint) and matched KL

| comparison | arm | reference | equal step | verdict_step | matched KL | verdict_kl |
|---|---|---|---|---|---|---|
| main | r1 | full | -0.0001 [-0.0073, +0.0075] | H0 supported (equivalent) | +0.0039 [+0.0011, +0.0066] | H0 supported (equivalent) |
| main | r4 | full | -0.0019 [-0.0084, +0.0049] | H0 supported (equivalent) | +0.0058 [+0.0009, +0.0109] | H0 supported (equivalent) |
| main | r16 | full | -0.0043 [-0.0108, +0.0025] | H0 supported (equivalent) | +0.0040 [+0.0004, +0.0074] | H0 supported (equivalent) |
| main | r64 | full | -0.0051 [-0.0127, +0.0027] | H0 supported (equivalent) | +0.0067 [+0.0034, +0.0098] | H0 supported (equivalent) |
| a2 | r16attn | full | -0.0070 [-0.0142, +0.0005] | H0 supported (equivalent) | +0.0066 [+0.0037, +0.0092] | H0 supported (equivalent) |
| a2 | r16mlp | full | +0.0008 [-0.0055, +0.0074] | H0 supported (equivalent) | +0.0050 [+0.0018, +0.0082] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | r16 | -0.0027 [-0.0094, +0.0038] | H0 supported (equivalent) | +0.0032 [+0.0004, +0.0062] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | r16 | +0.0051 [-0.0004, +0.0106] | H0 supported (equivalent) | -0.0000 [-0.0035, +0.0036] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +0.0107 [+0.0043, +0.0172] | inconclusive | -0.0021 [-0.0075, +0.0036] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0160 [+0.0092, +0.0227] | inconclusive | +0.0005 [-0.0055, +0.0063] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0056 [-0.0125, +0.0013] | H0 supported (equivalent) | -0.0013 [-0.0058, +0.0031] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -0.0047 [-0.0118, +0.0025] | H0 supported (equivalent) | +0.0016 [-0.0028, +0.0057] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | full_b0.1 | -0.0382 [-0.0465, -0.0299] | H1 (meaningful difference) | +0.0092 [+0.0052, +0.0130] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | full_b0.1 | +0.0579 [+0.0493, +0.0673] | H1 (meaningful difference) | -0.0029 [-0.0077, +0.0021] | H0 supported (equivalent) |

## cosine_distance_v1: equal step (mean over the checkpoint steps) and matched KL

| comparison | arm | reference | equal step | verdict_step | matched KL | verdict_kl |
|---|---|---|---|---|---|---|
| main | r1 | full | +0.0004 [-0.0017, +0.0026] | H0 supported (equivalent) | +0.0039 [+0.0011, +0.0066] | H0 supported (equivalent) |
| main | r4 | full | -0.0051 [-0.0081, -0.0020] | H0 supported (equivalent) | +0.0058 [+0.0009, +0.0109] | H0 supported (equivalent) |
| main | r16 | full | -0.0041 [-0.0066, -0.0017] | H0 supported (equivalent) | +0.0040 [+0.0004, +0.0074] | H0 supported (equivalent) |
| main | r64 | full | -0.0047 [-0.0071, -0.0024] | H0 supported (equivalent) | +0.0067 [+0.0034, +0.0098] | H0 supported (equivalent) |
| a2 | r16attn | full | -0.0079 [-0.0105, -0.0055] | H0 supported (equivalent) | +0.0066 [+0.0037, +0.0092] | H0 supported (equivalent) |
| a2 | r16mlp | full | -0.0010 [-0.0036, +0.0017] | H0 supported (equivalent) | +0.0050 [+0.0018, +0.0082] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | r16 | -0.0038 [-0.0061, -0.0016] | H0 supported (equivalent) | +0.0032 [+0.0004, +0.0062] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | r16 | +0.0031 [+0.0006, +0.0057] | H0 supported (equivalent) | -0.0000 [-0.0035, +0.0036] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +0.0071 [+0.0027, +0.0117] | H0 supported (equivalent) | -0.0021 [-0.0075, +0.0036] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0070 [+0.0026, +0.0114] | H0 supported (equivalent) | +0.0005 [-0.0055, +0.0063] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0046 [-0.0069, -0.0023] | H0 supported (equivalent) | -0.0013 [-0.0058, +0.0031] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -0.0049 [-0.0071, -0.0027] | H0 supported (equivalent) | +0.0016 [-0.0028, +0.0057] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | full_b0.1 | -0.0283 [-0.0335, -0.0235] | H1 (meaningful difference) | +0.0092 [+0.0052, +0.0130] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | full_b0.1 | +0.0399 [+0.0362, +0.0437] | H1 (meaningful difference) | -0.0029 [-0.0077, +0.0021] | H0 supported (equivalent) |

## kl: arm minus reference at the final checkpoint

| comparison | arm | reference | equal step |
|---|---|---|---|
| main | r1 | full | +2.30 [+1.61, +2.96] |
| main | r4 | full | +9.05 [+8.42, +9.68] |
| main | r16 | full | +5.54 [+5.04, +6.05] |
| main | r64 | full | +5.59 [+5.05, +6.13] |
| a2 | r16attn | full | +9.26 [+8.52, +10.03] |
| a2 | r16mlp | full | +3.21 [+2.77, +3.64] |
| a2_vs_r16 | r16attn | r16 | +3.73 [+3.13, +4.35] |
| a2_vs_r16 | r16mlp | r16 | -2.33 [-2.84, -1.85] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -14.42 [-15.42, -13.45] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -6.44 [-7.67, -5.07] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | +0.39 [+0.33, +0.46] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.46 [+0.41, +0.52] |
| a1_frontier | full_b0.05 | full_b0.1 | +30.24 [+28.97, +31.45] |
| a1_frontier | full_b0.5 | full_b0.1 | -6.79 [-7.11, -6.46] |

## win_rate: arm minus reference at the final checkpoint

| comparison | arm | reference | equal step |
|---|---|---|---|
| main | r1 | full | -0.007 [-0.026, +0.011] |
| main | r4 | full | -0.008 [-0.021, +0.005] |
| main | r16 | full | +0.004 [-0.014, +0.022] |
| main | r64 | full | +0.014 [-0.004, +0.030] |
| a2 | r16attn | full | -0.005 [-0.019, +0.009] |
| a2 | r16mlp | full | +0.003 [-0.009, +0.015] |
| a2_vs_r16 | r16attn | r16 | -0.010 [-0.026, +0.008] |
| a2_vs_r16 | r16mlp | r16 | -0.001 [-0.017, +0.015] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.019 [-0.037, -0.001] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -0.039 [-0.055, -0.024] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | +0.005 [-0.006, +0.015] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.004 [-0.008, +0.016] |
| a1_frontier | full_b0.05 | full_b0.1 | +0.048 [+0.030, +0.067] |
| a1_frontier | full_b0.5 | full_b0.1 | -0.042 [-0.057, -0.027] |

## Other diversity metrics (exploratory): final checkpoint and matched KL

| comparison | arm | quantity | equal step | matched KL |
|---|---|---|---|---|
| main | r1 | vendi_v1 | -0.0065 [-0.0928, +0.0848] | +0.0445 [+0.0100, +0.0762] |
| main | r1 | ead_v1 | +0.0032 [-0.0006, +0.0069] | +0.0008 [-0.0008, +0.0024] |
| main | r1 | distinct1_v1 | +0.0050 [+0.0011, +0.0091] | -0.0008 [-0.0037, +0.0018] |
| main | r1 | distinct2_v1 | +0.0054 [+0.0018, +0.0091] | -0.0001 [-0.0027, +0.0020] |
| main | r4 | vendi_v1 | -0.0412 [-0.1193, +0.0402] | +0.0623 [-0.0052, +0.1305] |
| main | r4 | ead_v1 | +0.0099 [+0.0069, +0.0128] | +0.0006 [-0.0014, +0.0025] |
| main | r4 | distinct1_v1 | +0.0093 [+0.0051, +0.0135] | -0.0030 [-0.0073, +0.0008] |
| main | r4 | distinct2_v1 | +0.0107 [+0.0068, +0.0145] | -0.0012 [-0.0051, +0.0023] |
| main | r16 | vendi_v1 | -0.0608 [-0.1386, +0.0213] | +0.0379 [-0.0084, +0.0824] |
| main | r16 | ead_v1 | +0.0027 [-0.0035, +0.0073] | +0.0005 [-0.0018, +0.0027] |
| main | r16 | distinct1_v1 | +0.0046 [+0.0007, +0.0084] | -0.0022 [-0.0055, +0.0006] |
| main | r16 | distinct2_v1 | +0.0049 [+0.0011, +0.0087] | -0.0011 [-0.0045, +0.0018] |
| main | r64 | vendi_v1 | -0.0674 [-0.1495, +0.0192] | +0.0758 [+0.0363, +0.1115] |
| main | r64 | ead_v1 | +0.0025 [-0.0007, +0.0059] | +0.0006 [-0.0017, +0.0029] |
| main | r64 | distinct1_v1 | +0.0013 [-0.0031, +0.0057] | -0.0019 [-0.0046, +0.0007] |
| main | r64 | distinct2_v1 | +0.0016 [-0.0030, +0.0063] | -0.0012 [-0.0045, +0.0021] |
| a2 | r16attn | vendi_v1 | -0.0838 [-0.1722, +0.0088] | +0.0738 [+0.0365, +0.1081] |
| a2 | r16attn | ead_v1 | +0.0076 [+0.0040, +0.0110] | -0.0003 [-0.0029, +0.0022] |
| a2 | r16attn | distinct1_v1 | +0.0070 [+0.0026, +0.0114] | -0.0017 [-0.0051, +0.0017] |
| a2 | r16attn | distinct2_v1 | +0.0101 [+0.0058, +0.0143] | -0.0009 [-0.0048, +0.0025] |
| a2 | r16mlp | vendi_v1 | +0.0057 [-0.0724, +0.0867] | +0.0561 [+0.0242, +0.0876] |
| a2 | r16mlp | ead_v1 | +0.0040 [+0.0002, +0.0074] | +0.0002 [-0.0018, +0.0016] |
| a2 | r16mlp | distinct1_v1 | +0.0044 [+0.0010, +0.0081] | -0.0014 [-0.0039, +0.0009] |
| a2 | r16mlp | distinct2_v1 | +0.0056 [+0.0024, +0.0088] | -0.0004 [-0.0023, +0.0011] |
| a2_vs_r16 | r16attn | vendi_v1 | -0.0230 [-0.1000, +0.0558] | +0.0430 [+0.0072, +0.0800] |
| a2_vs_r16 | r16attn | ead_v1 | +0.0049 [+0.0009, +0.0095] | +0.0003 [-0.0012, +0.0016] |
| a2_vs_r16 | r16attn | distinct1_v1 | +0.0024 [-0.0024, +0.0073] | -0.0002 [-0.0034, +0.0028] |
| a2_vs_r16 | r16attn | distinct2_v1 | +0.0052 [+0.0011, +0.0093] | +0.0005 [-0.0026, +0.0032] |
| a2_vs_r16 | r16mlp | vendi_v1 | +0.0666 [+0.0042, +0.1308] | +0.0016 [-0.0394, +0.0427] |
| a2_vs_r16 | r16mlp | ead_v1 | +0.0013 [-0.0025, +0.0057] | -0.0002 [-0.0023, +0.0017] |
| a2_vs_r16 | r16mlp | distinct1_v1 | -0.0002 [-0.0044, +0.0045] | +0.0000 [-0.0028, +0.0031] |
| a2_vs_r16 | r16mlp | distinct2_v1 | +0.0007 [-0.0025, +0.0040] | +0.0002 [-0.0020, +0.0026] |
| a1_b0.05 | r64_b0.05 | vendi_v1 | +0.1367 [+0.0665, +0.2072] | -0.0253 [-0.0891, +0.0401] |
| a1_b0.05 | r64_b0.05 | ead_v1 | +0.0088 [+0.0051, +0.0128] | -0.0030 [-0.0052, -0.0008] |
| a1_b0.05 | r64_b0.05 | distinct1_v1 | +0.0048 [+0.0002, +0.0091] | -0.0020 [-0.0052, +0.0012] |
| a1_b0.05 | r64_b0.05 | distinct2_v1 | +0.0097 [+0.0040, +0.0156] | -0.0037 [-0.0075, +0.0002] |
| a1_b0.05 | r4_b0.05 | vendi_v1 | +0.1781 [+0.1062, +0.2489] | -0.0054 [-0.0727, +0.0604] |
| a1_b0.05 | r4_b0.05 | ead_v1 | +0.0177 [+0.0146, +0.0211] | +0.0000 [-0.0014, +0.0013] |
| a1_b0.05 | r4_b0.05 | distinct1_v1 | +0.0171 [+0.0124, +0.0221] | +0.0008 [-0.0022, +0.0035] |
| a1_b0.05 | r4_b0.05 | distinct2_v1 | +0.0224 [+0.0170, +0.0282] | +0.0002 [-0.0025, +0.0025] |
| a1_b0.5 | r64_b0.5 | vendi_v1 | -0.0952 [-0.1759, -0.0121] | -0.0043 [-0.0527, +0.0443] |
| a1_b0.5 | r64_b0.5 | ead_v1 | -0.0008 [-0.0047, +0.0024] | -0.0005 [-0.0030, +0.0014] |
| a1_b0.5 | r64_b0.5 | distinct1_v1 | +0.0001 [-0.0030, +0.0031] | -0.0004 [-0.0025, +0.0019] |
| a1_b0.5 | r64_b0.5 | distinct2_v1 | +0.0001 [-0.0030, +0.0032] | +0.0003 [-0.0016, +0.0023] |
| a1_b0.5 | r4_b0.5 | vendi_v1 | -0.0674 [-0.1576, +0.0238] | +0.0253 [-0.0246, +0.0744] |
| a1_b0.5 | r4_b0.5 | ead_v1 | +0.0011 [-0.0019, +0.0041] | +0.0004 [-0.0012, +0.0020] |
| a1_b0.5 | r4_b0.5 | distinct1_v1 | +0.0008 [-0.0027, +0.0041] | +0.0007 [-0.0018, +0.0033] |
| a1_b0.5 | r4_b0.5 | distinct2_v1 | +0.0007 [-0.0036, +0.0049] | +0.0007 [-0.0015, +0.0029] |
| a1_frontier | full_b0.05 | vendi_v1 | -0.4356 [-0.5338, -0.3384] | +0.1008 [+0.0569, +0.1425] |
| a1_frontier | full_b0.05 | ead_v1 | -0.0130 [-0.0168, -0.0093] | +0.0002 [-0.0032, +0.0037] |
| a1_frontier | full_b0.05 | distinct1_v1 | -0.0152 [-0.0198, -0.0106] | -0.0011 [-0.0047, +0.0026] |
| a1_frontier | full_b0.05 | distinct2_v1 | -0.0213 [-0.0268, -0.0156] | -0.0004 [-0.0039, +0.0028] |
| a1_frontier | full_b0.5 | vendi_v1 | +0.6159 [+0.5068, +0.7323] | -0.0289 [-0.0852, +0.0276] |
| a1_frontier | full_b0.5 | ead_v1 | +0.0028 [-0.0003, +0.0057] | +0.0010 [-0.0014, +0.0043] |
| a1_frontier | full_b0.5 | distinct1_v1 | +0.0168 [+0.0129, +0.0208] | -0.0015 [-0.0046, +0.0014] |
| a1_frontier | full_b0.5 | distinct2_v1 | +0.0140 [+0.0100, +0.0179] | -0.0013 [-0.0036, +0.0010] |
