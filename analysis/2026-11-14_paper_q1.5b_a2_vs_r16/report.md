# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r16attn | +0.0028 | 0.0021 | [-0.0007, +0.0063] | 0.00 to 9.00 | 3794 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16mlp | -0.0023 | 0.0022 | [-0.0059, +0.0014] | 0.00 to 7.73 | 3094 | H0 supported (equivalent) |
| kl | vendi_v1 | r16attn | +0.0182 | 0.0237 | [-0.0212, +0.0573] | 0.00 to 9.00 | 3794 | exploratory |
| kl | vendi_v1 | r16mlp | -0.0188 | 0.0231 | [-0.0566, +0.0186] | 0.00 to 7.73 | 3094 | exploratory |
| kl | ead_v1 | r16attn | -0.0003 | 0.0013 | [-0.0025, +0.0018] | 0.00 to 9.00 | 3794 | exploratory |
| kl | ead_v1 | r16mlp | -0.0014 | 0.0012 | [-0.0034, +0.0004] | 0.00 to 7.73 | 3094 | exploratory |
| kl | distinct1_v1 | r16attn | -0.0042 | 0.0019 | [-0.0072, -0.0009] | 0.00 to 9.00 | 3794 | exploratory |
| kl | distinct1_v1 | r16mlp | -0.0007 | 0.0016 | [-0.0033, +0.0019] | 0.00 to 7.73 | 3094 | exploratory |
| kl | distinct2_v1 | r16attn | -0.0021 | 0.0017 | [-0.0051, +0.0006] | 0.00 to 9.00 | 3794 | exploratory |
| kl | distinct2_v1 | r16mlp | -0.0017 | 0.0015 | [-0.0042, +0.0008] | 0.00 to 7.73 | 3094 | exploratory |
| win_rate | cosine_distance_v1 | r16attn | +0.0038 | 0.0069 | [-0.0080, +0.0148] | 0.50 to 0.56 | 3870 | exploratory |
| win_rate | cosine_distance_v1 | r16mlp | +0.0029 | 0.0056 | [-0.0057, +0.0127] | 0.50 to 0.56 | 3839 | exploratory |
| win_rate | vendi_v1 | r16attn | +0.0289 | 0.0541 | [-0.0618, +0.1153] | 0.50 to 0.56 | 3870 | exploratory |
| win_rate | vendi_v1 | r16mlp | +0.0242 | 0.0507 | [-0.0551, +0.1132] | 0.50 to 0.56 | 3839 | exploratory |
| win_rate | ead_v1 | r16attn | -0.0008 | 0.0025 | [-0.0051, +0.0031] | 0.50 to 0.56 | 3870 | exploratory |
| win_rate | ead_v1 | r16mlp | -0.0050 | 0.0020 | [-0.0086, -0.0021] | 0.50 to 0.56 | 3839 | exploratory |
| win_rate | distinct1_v1 | r16attn | +0.0008 | 0.0042 | [-0.0063, +0.0076] | 0.50 to 0.56 | 3870 | exploratory |
| win_rate | distinct1_v1 | r16mlp | -0.0009 | 0.0036 | [-0.0067, +0.0051] | 0.50 to 0.56 | 3839 | exploratory |
| win_rate | distinct2_v1 | r16attn | -0.0007 | 0.0027 | [-0.0054, +0.0035] | 0.50 to 0.56 | 3870 | exploratory |
| win_rate | distinct2_v1 | r16mlp | -0.0044 | 0.0028 | [-0.0090, +0.0002] | 0.50 to 0.56 | 3839 | exploratory |
