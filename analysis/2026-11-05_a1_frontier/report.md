# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | full_b0.05 | +0.0092 | 0.0024 | [+0.0052, +0.0130] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | full_b0.5 | -0.0029 | 0.0030 | [-0.0077, +0.0021] | 0.00 to 0.27 | 4426 | H0 supported (equivalent) |
| kl | vendi_v1 | full_b0.05 | +0.1008 | 0.0261 | [+0.0569, +0.1425] | 0.00 to 7.00 | 4172 | exploratory |
| kl | vendi_v1 | full_b0.5 | -0.0289 | 0.0344 | [-0.0852, +0.0276] | 0.00 to 0.27 | 4426 | exploratory |
| kl | ead_v1 | full_b0.05 | +0.0002 | 0.0021 | [-0.0032, +0.0037] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | full_b0.5 | +0.0010 | 0.0018 | [-0.0014, +0.0043] | 0.00 to 0.27 | 4426 | exploratory |
| kl | distinct1_v1 | full_b0.05 | -0.0011 | 0.0022 | [-0.0047, +0.0026] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | full_b0.5 | -0.0015 | 0.0018 | [-0.0046, +0.0014] | 0.00 to 0.27 | 4426 | exploratory |
| kl | distinct2_v1 | full_b0.05 | -0.0004 | 0.0021 | [-0.0039, +0.0028] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | full_b0.5 | -0.0013 | 0.0014 | [-0.0036, +0.0010] | 0.00 to 0.27 | 4426 | exploratory |
| win_rate | cosine_distance_v1 | full_b0.05 | +0.0047 | 0.0064 | [-0.0075, +0.0134] | 0.50 to 0.55 | 2778 | exploratory |
| win_rate | cosine_distance_v1 | full_b0.5 | +0.0052 | 0.0045 | [-0.0015, +0.0133] | 0.50 to 0.52 | 3418 | exploratory |
| win_rate | vendi_v1 | full_b0.05 | +0.0470 | 0.0678 | [-0.0844, +0.1375] | 0.50 to 0.55 | 2778 | exploratory |
| win_rate | vendi_v1 | full_b0.5 | +0.0490 | 0.0516 | [-0.0287, +0.1394] | 0.50 to 0.52 | 3418 | exploratory |
| win_rate | ead_v1 | full_b0.05 | +0.0009 | 0.0013 | [-0.0012, +0.0030] | 0.50 to 0.55 | 2778 | exploratory |
| win_rate | ead_v1 | full_b0.5 | +0.0001 | 0.0016 | [-0.0024, +0.0029] | 0.50 to 0.52 | 3418 | exploratory |
| win_rate | distinct1_v1 | full_b0.05 | +0.0006 | 0.0022 | [-0.0035, +0.0038] | 0.50 to 0.55 | 2778 | exploratory |
| win_rate | distinct1_v1 | full_b0.5 | +0.0005 | 0.0020 | [-0.0023, +0.0042] | 0.50 to 0.52 | 3418 | exploratory |
| win_rate | distinct2_v1 | full_b0.05 | +0.0007 | 0.0016 | [-0.0026, +0.0028] | 0.50 to 0.55 | 2778 | exploratory |
| win_rate | distinct2_v1 | full_b0.5 | -0.0003 | 0.0015 | [-0.0026, +0.0023] | 0.50 to 0.52 | 3418 | exploratory |
