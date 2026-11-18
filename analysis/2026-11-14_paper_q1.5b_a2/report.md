# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r16attn | -0.0007 | 0.0017 | [-0.0036, +0.0021] | 0.00 to 13.38 | 3325 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16mlp | -0.0079 | 0.0024 | [-0.0119, -0.0039] | 0.00 to 7.73 | 3094 | H0 supported (equivalent) |
| kl | vendi_v1 | r16attn | -0.0184 | 0.0223 | [-0.0563, +0.0171] | 0.00 to 13.38 | 3325 | exploratory |
| kl | vendi_v1 | r16mlp | -0.0773 | 0.0239 | [-0.1179, -0.0387] | 0.00 to 7.73 | 3094 | exploratory |
| kl | ead_v1 | r16attn | +0.0014 | 0.0022 | [-0.0021, +0.0052] | 0.00 to 13.38 | 3325 | exploratory |
| kl | ead_v1 | r16mlp | -0.0022 | 0.0023 | [-0.0057, +0.0016] | 0.00 to 7.73 | 3094 | exploratory |
| kl | distinct1_v1 | r16attn | +0.0011 | 0.0011 | [-0.0009, +0.0028] | 0.00 to 13.38 | 3325 | exploratory |
| kl | distinct1_v1 | r16mlp | +0.0003 | 0.0020 | [-0.0032, +0.0035] | 0.00 to 7.73 | 3094 | exploratory |
| kl | distinct2_v1 | r16attn | +0.0020 | 0.0021 | [-0.0014, +0.0053] | 0.00 to 13.38 | 3325 | exploratory |
| kl | distinct2_v1 | r16mlp | -0.0021 | 0.0020 | [-0.0055, +0.0011] | 0.00 to 7.73 | 3094 | exploratory |
| win_rate | cosine_distance_v1 | r16attn | +0.0067 | 0.0094 | [-0.0089, +0.0219] | 0.50 to 0.56 | 3938 | exploratory |
| win_rate | cosine_distance_v1 | r16mlp | +0.0059 | 0.0084 | [-0.0074, +0.0200] | 0.50 to 0.56 | 3898 | exploratory |
| win_rate | vendi_v1 | r16attn | +0.0384 | 0.0725 | [-0.0794, +0.1553] | 0.50 to 0.56 | 3938 | exploratory |
| win_rate | vendi_v1 | r16mlp | +0.0338 | 0.0696 | [-0.0729, +0.1541] | 0.50 to 0.56 | 3898 | exploratory |
| win_rate | ead_v1 | r16attn | -0.0029 | 0.0032 | [-0.0080, +0.0026] | 0.50 to 0.56 | 3938 | exploratory |
| win_rate | ead_v1 | r16mlp | -0.0072 | 0.0031 | [-0.0119, -0.0017] | 0.50 to 0.56 | 3898 | exploratory |
| win_rate | distinct1_v1 | r16attn | -0.0002 | 0.0035 | [-0.0052, +0.0063] | 0.50 to 0.56 | 3938 | exploratory |
| win_rate | distinct1_v1 | r16mlp | -0.0018 | 0.0028 | [-0.0050, +0.0041] | 0.50 to 0.56 | 3898 | exploratory |
| win_rate | distinct2_v1 | r16attn | -0.0024 | 0.0025 | [-0.0058, +0.0025] | 0.50 to 0.56 | 3938 | exploratory |
| win_rate | distinct2_v1 | r16mlp | -0.0061 | 0.0028 | [-0.0095, -0.0005] | 0.50 to 0.56 | 3898 | exploratory |
