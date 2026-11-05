# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r16attn | +0.0032 | 0.0018 | [+0.0004, +0.0062] | 0.00 to 12.27 | 3336 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16mlp | -0.0000 | 0.0022 | [-0.0035, +0.0036] | 0.00 to 9.93 | 3555 | H0 supported (equivalent) |
| kl | vendi_v1 | r16attn | +0.0430 | 0.0221 | [+0.0072, +0.0800] | 0.00 to 12.27 | 3336 | exploratory |
| kl | vendi_v1 | r16mlp | +0.0016 | 0.0250 | [-0.0394, +0.0427] | 0.00 to 9.93 | 3555 | exploratory |
| kl | ead_v1 | r16attn | +0.0003 | 0.0009 | [-0.0012, +0.0016] | 0.00 to 12.27 | 3336 | exploratory |
| kl | ead_v1 | r16mlp | -0.0002 | 0.0012 | [-0.0023, +0.0017] | 0.00 to 9.93 | 3555 | exploratory |
| kl | distinct1_v1 | r16attn | -0.0002 | 0.0019 | [-0.0034, +0.0028] | 0.00 to 12.27 | 3336 | exploratory |
| kl | distinct1_v1 | r16mlp | +0.0000 | 0.0018 | [-0.0028, +0.0031] | 0.00 to 9.93 | 3555 | exploratory |
| kl | distinct2_v1 | r16attn | +0.0005 | 0.0018 | [-0.0026, +0.0032] | 0.00 to 12.27 | 3336 | exploratory |
| kl | distinct2_v1 | r16mlp | +0.0002 | 0.0014 | [-0.0020, +0.0026] | 0.00 to 9.93 | 3555 | exploratory |
| win_rate | cosine_distance_v1 | r16attn | +0.0015 | 0.0081 | [-0.0122, +0.0143] | 0.50 to 0.55 | 3909 | exploratory |
| win_rate | cosine_distance_v1 | r16mlp | +0.0007 | 0.0074 | [-0.0116, +0.0126] | 0.50 to 0.55 | 3931 | exploratory |
| win_rate | vendi_v1 | r16attn | +0.0184 | 0.0753 | [-0.1074, +0.1394] | 0.50 to 0.55 | 3909 | exploratory |
| win_rate | vendi_v1 | r16mlp | +0.0082 | 0.0667 | [-0.1026, +0.1148] | 0.50 to 0.55 | 3931 | exploratory |
| win_rate | ead_v1 | r16attn | -0.0011 | 0.0013 | [-0.0030, +0.0010] | 0.50 to 0.55 | 3909 | exploratory |
| win_rate | ead_v1 | r16mlp | -0.0004 | 0.0011 | [-0.0021, +0.0013] | 0.50 to 0.55 | 3931 | exploratory |
| win_rate | distinct1_v1 | r16attn | +0.0007 | 0.0021 | [-0.0027, +0.0041] | 0.50 to 0.55 | 3909 | exploratory |
| win_rate | distinct1_v1 | r16mlp | -0.0010 | 0.0021 | [-0.0043, +0.0026] | 0.50 to 0.55 | 3931 | exploratory |
| win_rate | distinct2_v1 | r16attn | +0.0005 | 0.0016 | [-0.0021, +0.0032] | 0.50 to 0.55 | 3909 | exploratory |
| win_rate | distinct2_v1 | r16mlp | -0.0007 | 0.0015 | [-0.0031, +0.0018] | 0.50 to 0.55 | 3931 | exploratory |
