# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r16attn | +0.0066 | 0.0017 | [+0.0037, +0.0092] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16mlp | +0.0050 | 0.0019 | [+0.0018, +0.0082] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | vendi_v1 | r16attn | +0.0738 | 0.0219 | [+0.0365, +0.1081] | 0.00 to 7.00 | 4172 | exploratory |
| kl | vendi_v1 | r16mlp | +0.0561 | 0.0195 | [+0.0242, +0.0876] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r16attn | -0.0003 | 0.0016 | [-0.0029, +0.0022] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r16mlp | +0.0002 | 0.0011 | [-0.0018, +0.0016] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r16attn | -0.0017 | 0.0021 | [-0.0051, +0.0017] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r16mlp | -0.0014 | 0.0015 | [-0.0039, +0.0009] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r16attn | -0.0009 | 0.0023 | [-0.0048, +0.0025] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r16mlp | -0.0004 | 0.0011 | [-0.0023, +0.0011] | 0.00 to 7.00 | 4172 | exploratory |
| win_rate | cosine_distance_v1 | r16attn | +0.0026 | 0.0065 | [-0.0086, +0.0127] | 0.50 to 0.55 | 3336 | exploratory |
| win_rate | cosine_distance_v1 | r16mlp | +0.0019 | 0.0055 | [-0.0075, +0.0104] | 0.50 to 0.55 | 3418 | exploratory |
| win_rate | vendi_v1 | r16attn | +0.0275 | 0.0660 | [-0.0878, +0.1289] | 0.50 to 0.55 | 3336 | exploratory |
| win_rate | vendi_v1 | r16mlp | +0.0200 | 0.0552 | [-0.0776, +0.1037] | 0.50 to 0.55 | 3418 | exploratory |
| win_rate | ead_v1 | r16attn | +0.0005 | 0.0014 | [-0.0019, +0.0028] | 0.50 to 0.55 | 3336 | exploratory |
| win_rate | ead_v1 | r16mlp | +0.0012 | 0.0013 | [-0.0010, +0.0034] | 0.50 to 0.55 | 3418 | exploratory |
| win_rate | distinct1_v1 | r16attn | +0.0014 | 0.0018 | [-0.0018, +0.0041] | 0.50 to 0.55 | 3336 | exploratory |
| win_rate | distinct1_v1 | r16mlp | -0.0003 | 0.0017 | [-0.0032, +0.0024] | 0.50 to 0.55 | 3418 | exploratory |
| win_rate | distinct2_v1 | r16attn | +0.0009 | 0.0016 | [-0.0019, +0.0032] | 0.50 to 0.55 | 3336 | exploratory |
| win_rate | distinct2_v1 | r16mlp | -0.0003 | 0.0013 | [-0.0026, +0.0017] | 0.50 to 0.55 | 3418 | exploratory |
