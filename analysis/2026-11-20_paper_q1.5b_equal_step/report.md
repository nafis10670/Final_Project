# Equal-step against matched-KL comparison (Qwen2.5-1.5B-Instruct)

Primary metric cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, one shared prompt draw per resample). Equal-step verdicts are exploratory: they show what a step-matched study would conclude. The primary test is the matched-KL one.

## cosine_distance_v1: equal step (at the final checkpoint) and matched KL

| comparison | arm | reference | equal step | verdict_step | matched KL | verdict_kl |
|---|---|---|---|---|---|---|
| main | r1 | full | +0.0171 [+0.0112, +0.0235] | inconclusive | +0.0020 [-0.0010, +0.0050] | H0 supported (equivalent) |
| main | r4 | full | +0.0121 [+0.0071, +0.0173] | inconclusive | -0.0034 [-0.0062, -0.0008] | H0 supported (equivalent) |
| main | r16 | full | +0.0192 [+0.0132, +0.0258] | inconclusive | -0.0051 [-0.0089, -0.0014] | H0 supported (equivalent) |
| main | r64 | full | +0.0165 [+0.0103, +0.0233] | inconclusive | -0.0062 [-0.0096, -0.0028] | H0 supported (equivalent) |
| a2 | r16attn | full | +0.0090 [+0.0041, +0.0143] | H0 supported (equivalent) | -0.0007 [-0.0036, +0.0021] | H0 supported (equivalent) |
| a2 | r16mlp | full | +0.0186 [+0.0128, +0.0250] | inconclusive | -0.0079 [-0.0119, -0.0039] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | r16 | -0.0102 [-0.0157, -0.0047] | H0 supported (equivalent) | +0.0028 [-0.0007, +0.0063] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | r16 | -0.0006 [-0.0060, +0.0047] | H0 supported (equivalent) | -0.0023 [-0.0059, +0.0014] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0102 [+0.0036, +0.0167] | inconclusive | +0.0110 [+0.0055, +0.0160] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +0.0041 [-0.0006, +0.0087] | H0 supported (equivalent) | +0.0004 [-0.0039, +0.0045] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.0072 [+0.0008, +0.0135] | H0 supported (equivalent) | -0.0026 [-0.0061, +0.0008] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | full_b0.5 | +0.0146 [+0.0077, +0.0217] | inconclusive | -0.0008 [-0.0045, +0.0029] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | full_b0.1 | -0.0168 [-0.0221, -0.0116] | inconclusive | +0.0009 [-0.0035, +0.0063] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | full_b0.1 | +0.0550 [+0.0455, +0.0650] | H1 (meaningful difference) | -0.0110 [-0.0151, -0.0068] | H0 supported (equivalent) |

## cosine_distance_v1: equal step (mean over the checkpoint steps) and matched KL

| comparison | arm | reference | equal step | verdict_step | matched KL | verdict_kl |
|---|---|---|---|---|---|---|
| main | r1 | full | +0.0061 [+0.0035, +0.0089] | H0 supported (equivalent) | +0.0020 [-0.0010, +0.0050] | H0 supported (equivalent) |
| main | r4 | full | +0.0069 [+0.0046, +0.0093] | H0 supported (equivalent) | -0.0034 [-0.0062, -0.0008] | H0 supported (equivalent) |
| main | r16 | full | +0.0108 [+0.0078, +0.0140] | H0 supported (equivalent) | -0.0051 [-0.0089, -0.0014] | H0 supported (equivalent) |
| main | r64 | full | +0.0121 [+0.0091, +0.0153] | H0 supported (equivalent) | -0.0062 [-0.0096, -0.0028] | H0 supported (equivalent) |
| a2 | r16attn | full | +0.0044 [+0.0020, +0.0069] | H0 supported (equivalent) | -0.0007 [-0.0036, +0.0021] | H0 supported (equivalent) |
| a2 | r16mlp | full | +0.0123 [+0.0093, +0.0154] | H0 supported (equivalent) | -0.0079 [-0.0119, -0.0039] | H0 supported (equivalent) |
| a2_vs_r16 | r16attn | r16 | -0.0064 [-0.0091, -0.0037] | H0 supported (equivalent) | +0.0028 [-0.0007, +0.0063] | H0 supported (equivalent) |
| a2_vs_r16 | r16mlp | r16 | +0.0014 [-0.0010, +0.0038] | H0 supported (equivalent) | -0.0023 [-0.0059, +0.0014] | H0 supported (equivalent) |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0004 [-0.0034, +0.0042] | H0 supported (equivalent) | +0.0110 [+0.0055, +0.0160] | H0 supported (equivalent) |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.0007 [-0.0034, +0.0019] | H0 supported (equivalent) | +0.0004 [-0.0039, +0.0045] | H0 supported (equivalent) |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.0037 [+0.0015, +0.0059] | H0 supported (equivalent) | -0.0026 [-0.0061, +0.0008] | H0 supported (equivalent) |
| a1_b0.5 | r64_b0.5 | full_b0.5 | +0.0084 [+0.0061, +0.0107] | H0 supported (equivalent) | -0.0008 [-0.0045, +0.0029] | H0 supported (equivalent) |
| a1_frontier | full_b0.05 | full_b0.1 | -0.0132 [-0.0158, -0.0105] | H0 supported (equivalent) | +0.0009 [-0.0035, +0.0063] | H0 supported (equivalent) |
| a1_frontier | full_b0.5 | full_b0.1 | +0.0375 [+0.0320, +0.0433] | H1 (meaningful difference) | -0.0110 [-0.0151, -0.0068] | H0 supported (equivalent) |

## kl: arm minus reference at the final checkpoint

| comparison | arm | reference | equal step |
|---|---|---|---|
| main | r1 | full | -0.31 [-1.41, +0.75] |
| main | r4 | full | -4.42 [-5.46, -3.46] |
| main | r16 | full | -8.88 [-9.84, -7.98] |
| main | r64 | full | -10.51 [-11.47, -9.60] |
| a2 | r16attn | full | -4.13 [-5.18, -3.13] |
| a2 | r16mlp | full | -10.27 [-11.24, -9.37] |
| a2_vs_r16 | r16attn | r16 | +4.75 [+4.11, +5.40] |
| a2_vs_r16 | r16mlp | r16 | -1.40 [-1.67, -1.13] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +15.41 [+13.44, +17.42] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +1.69 [+0.68, +2.71] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -0.36 [-0.43, -0.30] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.48 [-0.54, -0.43] |
| a1_frontier | full_b0.05 | full_b0.1 | +12.38 [+11.07, +13.68] |
| a1_frontier | full_b0.5 | full_b0.1 | -17.30 [-18.35, -16.27] |

## win_rate: arm minus reference at the final checkpoint

| comparison | arm | reference | equal step |
|---|---|---|---|
| main | r1 | full | -0.047 [-0.064, -0.030] |
| main | r4 | full | -0.029 [-0.047, -0.012] |
| main | r16 | full | -0.010 [-0.027, +0.006] |
| main | r64 | full | -0.008 [-0.025, +0.011] |
| a2 | r16attn | full | -0.019 [-0.033, -0.003] |
| a2 | r16mlp | full | -0.019 [-0.036, -0.002] |
| a2_vs_r16 | r16attn | r16 | -0.008 [-0.020, +0.004] |
| a2_vs_r16 | r16mlp | r16 | -0.009 [-0.021, +0.004] |
| a1_b0.05 | r4_b0.05 | full_b0.05 | -0.087 [-0.105, -0.069] |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.018 [-0.034, -0.002] |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -0.009 [-0.023, +0.005] |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.004 [-0.018, +0.009] |
| a1_frontier | full_b0.05 | full_b0.1 | +0.040 [+0.020, +0.059] |
| a1_frontier | full_b0.5 | full_b0.1 | -0.046 [-0.069, -0.024] |

## Other diversity metrics (exploratory): final checkpoint and matched KL

| comparison | arm | quantity | equal step | matched KL |
|---|---|---|---|---|
| main | r1 | vendi_v1 | +0.1600 [+0.1013, +0.2200] | +0.0179 [-0.0165, +0.0503] |
| main | r1 | ead_v1 | +0.0204 [+0.0156, +0.0260] | +0.0037 [+0.0006, +0.0067] |
| main | r1 | distinct1_v1 | +0.0178 [+0.0132, +0.0228] | +0.0058 [+0.0028, +0.0087] |
| main | r1 | distinct2_v1 | +0.0254 [+0.0195, +0.0318] | +0.0067 [+0.0042, +0.0090] |
| main | r4 | vendi_v1 | +0.1212 [+0.0647, +0.1763] | -0.0364 [-0.0694, -0.0047] |
| main | r4 | ead_v1 | +0.0165 [+0.0111, +0.0235] | +0.0026 [-0.0005, +0.0061] |
| main | r4 | distinct1_v1 | +0.0158 [+0.0108, +0.0206] | +0.0066 [+0.0039, +0.0095] |
| main | r4 | distinct2_v1 | +0.0207 [+0.0150, +0.0259] | +0.0055 [+0.0024, +0.0087] |
| main | r16 | vendi_v1 | +0.1683 [+0.1090, +0.2294] | -0.0530 [-0.0934, -0.0139] |
| main | r16 | ead_v1 | +0.0086 [+0.0048, +0.0129] | -0.0001 [-0.0034, +0.0037] |
| main | r16 | distinct1_v1 | +0.0110 [+0.0065, +0.0155] | +0.0030 [-0.0003, +0.0058] |
| main | r16 | distinct2_v1 | +0.0113 [+0.0067, +0.0159] | +0.0013 [-0.0013, +0.0037] |
| main | r64 | vendi_v1 | +0.1361 [+0.0779, +0.1974] | -0.0695 [-0.1055, -0.0346] |
| main | r64 | ead_v1 | +0.0025 [-0.0025, +0.0068] | -0.0016 [-0.0050, +0.0021] |
| main | r64 | distinct1_v1 | +0.0088 [+0.0037, +0.0139] | +0.0014 [-0.0017, +0.0040] |
| main | r64 | distinct2_v1 | +0.0061 [+0.0000, +0.0116] | -0.0013 [-0.0044, +0.0014] |
| a2 | r16attn | vendi_v1 | +0.0791 [+0.0240, +0.1354] | -0.0184 [-0.0563, +0.0171] |
| a2 | r16attn | ead_v1 | +0.0141 [+0.0089, +0.0207] | +0.0014 [-0.0021, +0.0052] |
| a2 | r16attn | distinct1_v1 | +0.0089 [+0.0044, +0.0133] | +0.0011 [-0.0009, +0.0028] |
| a2 | r16attn | distinct2_v1 | +0.0159 [+0.0105, +0.0212] | +0.0020 [-0.0014, +0.0053] |
| a2 | r16mlp | vendi_v1 | +0.1659 [+0.1094, +0.2238] | -0.0773 [-0.1179, -0.0387] |
| a2 | r16mlp | ead_v1 | +0.0084 [+0.0042, +0.0132] | -0.0022 [-0.0057, +0.0016] |
| a2 | r16mlp | distinct1_v1 | +0.0124 [+0.0076, +0.0172] | +0.0003 [-0.0032, +0.0035] |
| a2 | r16mlp | distinct2_v1 | +0.0119 [+0.0072, +0.0165] | -0.0021 [-0.0055, +0.0011] |
| a2_vs_r16 | r16attn | vendi_v1 | -0.0892 [-0.1452, -0.0327] | +0.0182 [-0.0212, +0.0573] |
| a2_vs_r16 | r16attn | ead_v1 | +0.0055 [+0.0013, +0.0106] | -0.0003 [-0.0025, +0.0018] |
| a2_vs_r16 | r16attn | distinct1_v1 | -0.0021 [-0.0058, +0.0016] | -0.0042 [-0.0072, -0.0009] |
| a2_vs_r16 | r16attn | distinct2_v1 | +0.0046 [+0.0003, +0.0092] | -0.0021 [-0.0051, +0.0006] |
| a2_vs_r16 | r16mlp | vendi_v1 | -0.0025 [-0.0529, +0.0479] | -0.0188 [-0.0566, +0.0186] |
| a2_vs_r16 | r16mlp | ead_v1 | -0.0002 [-0.0038, +0.0035] | -0.0014 [-0.0034, +0.0004] |
| a2_vs_r16 | r16mlp | distinct1_v1 | +0.0014 [-0.0018, +0.0047] | -0.0007 [-0.0033, +0.0019] |
| a2_vs_r16 | r16mlp | distinct2_v1 | +0.0006 [-0.0032, +0.0044] | -0.0017 [-0.0042, +0.0008] |
| a1_b0.05 | r4_b0.05 | vendi_v1 | +0.1171 [+0.0372, +0.1922] | +0.1074 [+0.0496, +0.1601] |
| a1_b0.05 | r4_b0.05 | ead_v1 | +0.0283 [+0.0225, +0.0348] | +0.0101 [+0.0048, +0.0149] |
| a1_b0.05 | r4_b0.05 | distinct1_v1 | +0.0192 [+0.0132, +0.0256] | +0.0066 [+0.0015, +0.0106] |
| a1_b0.05 | r4_b0.05 | distinct2_v1 | +0.0335 [+0.0275, +0.0397] | +0.0110 [+0.0036, +0.0170] |
| a1_b0.05 | r64_b0.05 | vendi_v1 | +0.0394 [-0.0062, +0.0845] | -0.0038 [-0.0485, +0.0372] |
| a1_b0.05 | r64_b0.05 | ead_v1 | +0.0109 [+0.0055, +0.0176] | +0.0032 [+0.0004, +0.0058] |
| a1_b0.05 | r64_b0.05 | distinct1_v1 | +0.0072 [+0.0025, +0.0122] | +0.0028 [-0.0012, +0.0070] |
| a1_b0.05 | r64_b0.05 | distinct2_v1 | +0.0125 [+0.0069, +0.0182] | +0.0036 [+0.0002, +0.0069] |
| a1_b0.5 | r4_b0.5 | vendi_v1 | +0.0570 [-0.0053, +0.1209] | -0.0293 [-0.0655, +0.0040] |
| a1_b0.5 | r4_b0.5 | ead_v1 | -0.0026 [-0.0069, +0.0014] | -0.0008 [-0.0039, +0.0022] |
| a1_b0.5 | r4_b0.5 | distinct1_v1 | +0.0018 [-0.0018, +0.0056] | -0.0005 [-0.0031, +0.0019] |
| a1_b0.5 | r4_b0.5 | distinct2_v1 | -0.0008 [-0.0053, +0.0037] | -0.0018 [-0.0049, +0.0009] |
| a1_b0.5 | r64_b0.5 | vendi_v1 | +0.1358 [+0.0715, +0.2015] | -0.0129 [-0.0508, +0.0243] |
| a1_b0.5 | r64_b0.5 | ead_v1 | -0.0021 [-0.0067, +0.0024] | -0.0022 [-0.0052, +0.0008] |
| a1_b0.5 | r64_b0.5 | distinct1_v1 | +0.0018 [-0.0021, +0.0059] | -0.0015 [-0.0041, +0.0008] |
| a1_b0.5 | r64_b0.5 | distinct2_v1 | +0.0001 [-0.0045, +0.0048] | -0.0027 [-0.0060, +0.0004] |
| a1_frontier | full_b0.05 | vendi_v1 | -0.1660 [-0.2228, -0.1096] | +0.0092 [-0.0395, +0.0657] |
| a1_frontier | full_b0.05 | ead_v1 | -0.0058 [-0.0111, +0.0007] | -0.0017 [-0.0060, +0.0025] |
| a1_frontier | full_b0.05 | distinct1_v1 | -0.0066 [-0.0121, -0.0011] | -0.0039 [-0.0061, -0.0012] |
| a1_frontier | full_b0.05 | distinct2_v1 | -0.0095 [-0.0160, -0.0031] | -0.0027 [-0.0057, +0.0004] |
| a1_frontier | full_b0.5 | vendi_v1 | +0.4524 [+0.3634, +0.5444] | -0.1159 [-0.1609, -0.0704] |
| a1_frontier | full_b0.5 | ead_v1 | -0.0044 [-0.0101, +0.0013] | -0.0056 [-0.0103, -0.0008] |
| a1_frontier | full_b0.5 | distinct1_v1 | +0.0192 [+0.0128, +0.0257] | -0.0051 [-0.0087, -0.0014] |
| a1_frontier | full_b0.5 | distinct2_v1 | +0.0033 [-0.0034, +0.0099] | -0.0057 [-0.0109, -0.0006] |
