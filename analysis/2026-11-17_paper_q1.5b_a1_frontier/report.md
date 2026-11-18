# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | full_b0.05 | +0.0009 | 0.0030 | [-0.0035, +0.0063] | 0.00 to 17.84 | 3221 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | full_b0.5 | -0.0110 | 0.0025 | [-0.0151, -0.0068] | 0.00 to 0.83 | 4002 | H0 supported (equivalent) |
| kl | vendi_v1 | full_b0.05 | +0.0092 | 0.0320 | [-0.0395, +0.0657] | 0.00 to 17.84 | 3221 | exploratory |
| kl | vendi_v1 | full_b0.5 | -0.1159 | 0.0277 | [-0.1609, -0.0704] | 0.00 to 0.83 | 4002 | exploratory |
| kl | ead_v1 | full_b0.05 | -0.0017 | 0.0026 | [-0.0060, +0.0025] | 0.00 to 17.84 | 3221 | exploratory |
| kl | ead_v1 | full_b0.5 | -0.0056 | 0.0029 | [-0.0103, -0.0008] | 0.00 to 0.83 | 4002 | exploratory |
| kl | distinct1_v1 | full_b0.05 | -0.0039 | 0.0015 | [-0.0061, -0.0012] | 0.00 to 17.84 | 3221 | exploratory |
| kl | distinct1_v1 | full_b0.5 | -0.0051 | 0.0022 | [-0.0087, -0.0014] | 0.00 to 0.83 | 4002 | exploratory |
| kl | distinct2_v1 | full_b0.05 | -0.0027 | 0.0019 | [-0.0057, +0.0004] | 0.00 to 17.84 | 3221 | exploratory |
| kl | distinct2_v1 | full_b0.5 | -0.0057 | 0.0031 | [-0.0109, -0.0006] | 0.00 to 0.83 | 4002 | exploratory |
| win_rate | cosine_distance_v1 | full_b0.05 | +0.0074 | 0.0109 | [-0.0111, +0.0248] | 0.50 to 0.57 | 3366 | exploratory |
| win_rate | cosine_distance_v1 | full_b0.5 | +0.0000 | 0.0064 | [-0.0077, +0.0130] | 0.50 to 0.54 | 4125 | exploratory |
| win_rate | vendi_v1 | full_b0.05 | +0.0598 | 0.0900 | [-0.0914, +0.2051] | 0.50 to 0.57 | 3366 | exploratory |
| win_rate | vendi_v1 | full_b0.5 | -0.0157 | 0.0531 | [-0.0796, +0.0910] | 0.50 to 0.54 | 4125 | exploratory |
| win_rate | ead_v1 | full_b0.05 | -0.0025 | 0.0035 | [-0.0080, +0.0033] | 0.50 to 0.57 | 3366 | exploratory |
| win_rate | ead_v1 | full_b0.5 | -0.0059 | 0.0032 | [-0.0113, -0.0007] | 0.50 to 0.54 | 4125 | exploratory |
| win_rate | distinct1_v1 | full_b0.05 | +0.0001 | 0.0042 | [-0.0061, +0.0073] | 0.50 to 0.57 | 3366 | exploratory |
| win_rate | distinct1_v1 | full_b0.5 | -0.0013 | 0.0021 | [-0.0040, +0.0027] | 0.50 to 0.54 | 4125 | exploratory |
| win_rate | distinct2_v1 | full_b0.05 | -0.0009 | 0.0026 | [-0.0045, +0.0040] | 0.50 to 0.57 | 3366 | exploratory |
| win_rate | distinct2_v1 | full_b0.5 | -0.0047 | 0.0029 | [-0.0095, +0.0002] | 0.50 to 0.54 | 4125 | exploratory |
