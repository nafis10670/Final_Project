# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r4_b0.05 | +0.0110 | 0.0032 | [+0.0055, +0.0160] | 0.00 to 30.87 | 3826 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r64_b0.05 | +0.0004 | 0.0026 | [-0.0039, +0.0045] | 0.00 to 30.87 | 3835 | H0 supported (equivalent) |
| kl | vendi_v1 | r4_b0.05 | +0.1074 | 0.0335 | [+0.0496, +0.1601] | 0.00 to 30.87 | 3826 | exploratory |
| kl | vendi_v1 | r64_b0.05 | -0.0038 | 0.0260 | [-0.0485, +0.0372] | 0.00 to 30.87 | 3835 | exploratory |
| kl | ead_v1 | r4_b0.05 | +0.0101 | 0.0031 | [+0.0048, +0.0149] | 0.00 to 30.87 | 3826 | exploratory |
| kl | ead_v1 | r64_b0.05 | +0.0032 | 0.0016 | [+0.0004, +0.0058] | 0.00 to 30.87 | 3835 | exploratory |
| kl | distinct1_v1 | r4_b0.05 | +0.0066 | 0.0028 | [+0.0015, +0.0106] | 0.00 to 30.87 | 3826 | exploratory |
| kl | distinct1_v1 | r64_b0.05 | +0.0028 | 0.0025 | [-0.0012, +0.0070] | 0.00 to 30.87 | 3835 | exploratory |
| kl | distinct2_v1 | r4_b0.05 | +0.0110 | 0.0041 | [+0.0036, +0.0170] | 0.00 to 30.87 | 3826 | exploratory |
| kl | distinct2_v1 | r64_b0.05 | +0.0036 | 0.0020 | [+0.0002, +0.0069] | 0.00 to 30.87 | 3835 | exploratory |
| win_rate | cosine_distance_v1 | r4_b0.05 | -0.0007 | 0.0079 | [-0.0123, +0.0132] | 0.50 to 0.55 | 3534 | exploratory |
| win_rate | cosine_distance_v1 | r64_b0.05 | +0.0010 | 0.0103 | [-0.0163, +0.0180] | 0.50 to 0.60 | 3914 | exploratory |
| win_rate | vendi_v1 | r4_b0.05 | -0.0064 | 0.0680 | [-0.1070, +0.1136] | 0.50 to 0.55 | 3534 | exploratory |
| win_rate | vendi_v1 | r64_b0.05 | +0.0001 | 0.0862 | [-0.1440, +0.1410] | 0.50 to 0.60 | 3914 | exploratory |
| win_rate | ead_v1 | r4_b0.05 | +0.0021 | 0.0037 | [-0.0043, +0.0079] | 0.50 to 0.55 | 3534 | exploratory |
| win_rate | ead_v1 | r64_b0.05 | +0.0009 | 0.0026 | [-0.0037, +0.0047] | 0.50 to 0.60 | 3914 | exploratory |
| win_rate | distinct1_v1 | r4_b0.05 | +0.0041 | 0.0041 | [-0.0023, +0.0110] | 0.50 to 0.55 | 3534 | exploratory |
| win_rate | distinct1_v1 | r64_b0.05 | -0.0006 | 0.0043 | [-0.0077, +0.0064] | 0.50 to 0.60 | 3914 | exploratory |
| win_rate | distinct2_v1 | r4_b0.05 | +0.0034 | 0.0035 | [-0.0024, +0.0090] | 0.50 to 0.55 | 3534 | exploratory |
| win_rate | distinct2_v1 | r64_b0.05 | -0.0005 | 0.0023 | [-0.0048, +0.0028] | 0.50 to 0.60 | 3914 | exploratory |
