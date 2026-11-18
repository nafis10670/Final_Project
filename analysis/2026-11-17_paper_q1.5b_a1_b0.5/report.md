# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r4_b0.5 | -0.0026 | 0.0021 | [-0.0061, +0.0008] | 0.00 to 0.43 | 3777 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r64_b0.5 | -0.0008 | 0.0023 | [-0.0045, +0.0029] | 0.00 to 0.30 | 2403 | H0 supported (equivalent) |
| kl | vendi_v1 | r4_b0.5 | -0.0293 | 0.0212 | [-0.0655, +0.0040] | 0.00 to 0.43 | 3777 | exploratory |
| kl | vendi_v1 | r64_b0.5 | -0.0129 | 0.0229 | [-0.0508, +0.0243] | 0.00 to 0.30 | 2403 | exploratory |
| kl | ead_v1 | r4_b0.5 | -0.0008 | 0.0019 | [-0.0039, +0.0022] | 0.00 to 0.43 | 3777 | exploratory |
| kl | ead_v1 | r64_b0.5 | -0.0022 | 0.0018 | [-0.0052, +0.0008] | 0.00 to 0.30 | 2403 | exploratory |
| kl | distinct1_v1 | r4_b0.5 | -0.0005 | 0.0015 | [-0.0031, +0.0019] | 0.00 to 0.43 | 3777 | exploratory |
| kl | distinct1_v1 | r64_b0.5 | -0.0015 | 0.0015 | [-0.0041, +0.0008] | 0.00 to 0.30 | 2403 | exploratory |
| kl | distinct2_v1 | r4_b0.5 | -0.0018 | 0.0018 | [-0.0049, +0.0009] | 0.00 to 0.43 | 3777 | exploratory |
| kl | distinct2_v1 | r64_b0.5 | -0.0027 | 0.0020 | [-0.0060, +0.0004] | 0.00 to 0.30 | 2403 | exploratory |
| win_rate | cosine_distance_v1 | r4_b0.5 | +0.0008 | 0.0035 | [-0.0048, +0.0066] | 0.50 to 0.52 | 2721 | exploratory |
| win_rate | cosine_distance_v1 | r64_b0.5 | +0.0040 | 0.0034 | [-0.0016, +0.0096] | 0.50 to 0.53 | 3157 | exploratory |
| win_rate | vendi_v1 | r4_b0.5 | +0.0020 | 0.0316 | [-0.0462, +0.0580] | 0.50 to 0.52 | 2721 | exploratory |
| win_rate | vendi_v1 | r64_b0.5 | +0.0313 | 0.0315 | [-0.0170, +0.0856] | 0.50 to 0.53 | 3157 | exploratory |
| win_rate | ead_v1 | r4_b0.5 | -0.0009 | 0.0020 | [-0.0038, +0.0026] | 0.50 to 0.52 | 2721 | exploratory |
| win_rate | ead_v1 | r64_b0.5 | -0.0012 | 0.0016 | [-0.0036, +0.0017] | 0.50 to 0.53 | 3157 | exploratory |
| win_rate | distinct1_v1 | r4_b0.5 | +0.0003 | 0.0015 | [-0.0022, +0.0027] | 0.50 to 0.52 | 2721 | exploratory |
| win_rate | distinct1_v1 | r64_b0.5 | +0.0004 | 0.0013 | [-0.0017, +0.0028] | 0.50 to 0.53 | 3157 | exploratory |
| win_rate | distinct2_v1 | r4_b0.5 | -0.0015 | 0.0018 | [-0.0045, +0.0015] | 0.50 to 0.52 | 2721 | exploratory |
| win_rate | distinct2_v1 | r64_b0.5 | -0.0015 | 0.0017 | [-0.0041, +0.0014] | 0.50 to 0.53 | 3157 | exploratory |
