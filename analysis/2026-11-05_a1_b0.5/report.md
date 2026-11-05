# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r64_b0.5 | -0.0013 | 0.0027 | [-0.0058, +0.0031] | 0.00 to 0.27 | 4381 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4_b0.5 | +0.0016 | 0.0026 | [-0.0028, +0.0057] | 0.00 to 0.27 | 4381 | H0 supported (equivalent) |
| kl | vendi_v1 | r64_b0.5 | -0.0043 | 0.0296 | [-0.0527, +0.0443] | 0.00 to 0.27 | 4381 | exploratory |
| kl | vendi_v1 | r4_b0.5 | +0.0253 | 0.0302 | [-0.0246, +0.0744] | 0.00 to 0.27 | 4381 | exploratory |
| kl | ead_v1 | r64_b0.5 | -0.0005 | 0.0014 | [-0.0030, +0.0014] | 0.00 to 0.27 | 4381 | exploratory |
| kl | ead_v1 | r4_b0.5 | +0.0004 | 0.0010 | [-0.0012, +0.0020] | 0.00 to 0.27 | 4381 | exploratory |
| kl | distinct1_v1 | r64_b0.5 | -0.0004 | 0.0013 | [-0.0025, +0.0019] | 0.00 to 0.27 | 4381 | exploratory |
| kl | distinct1_v1 | r4_b0.5 | +0.0007 | 0.0016 | [-0.0018, +0.0033] | 0.00 to 0.27 | 4381 | exploratory |
| kl | distinct2_v1 | r64_b0.5 | +0.0003 | 0.0012 | [-0.0016, +0.0023] | 0.00 to 0.27 | 4381 | exploratory |
| kl | distinct2_v1 | r4_b0.5 | +0.0007 | 0.0013 | [-0.0015, +0.0029] | 0.00 to 0.27 | 4381 | exploratory |
| win_rate | cosine_distance_v1 | r64_b0.5 | -0.0037 | 0.0038 | [-0.0102, +0.0023] | 0.50 to 0.52 | 3648 | exploratory |
| win_rate | cosine_distance_v1 | r4_b0.5 | -0.0007 | 0.0042 | [-0.0075, +0.0060] | 0.50 to 0.51 | 2961 | exploratory |
| win_rate | vendi_v1 | r64_b0.5 | -0.0338 | 0.0398 | [-0.1024, +0.0282] | 0.50 to 0.52 | 3648 | exploratory |
| win_rate | vendi_v1 | r4_b0.5 | -0.0037 | 0.0443 | [-0.0796, +0.0659] | 0.50 to 0.51 | 2961 | exploratory |
| win_rate | ead_v1 | r64_b0.5 | +0.0000 | 0.0014 | [-0.0020, +0.0024] | 0.50 to 0.52 | 3648 | exploratory |
| win_rate | ead_v1 | r4_b0.5 | +0.0006 | 0.0012 | [-0.0013, +0.0025] | 0.50 to 0.51 | 2961 | exploratory |
| win_rate | distinct1_v1 | r64_b0.5 | -0.0003 | 0.0015 | [-0.0027, +0.0022] | 0.50 to 0.52 | 3648 | exploratory |
| win_rate | distinct1_v1 | r4_b0.5 | -0.0004 | 0.0017 | [-0.0033, +0.0024] | 0.50 to 0.51 | 2961 | exploratory |
| win_rate | distinct2_v1 | r64_b0.5 | +0.0002 | 0.0016 | [-0.0024, +0.0028] | 0.50 to 0.52 | 3648 | exploratory |
| win_rate | distinct2_v1 | r4_b0.5 | -0.0001 | 0.0016 | [-0.0028, +0.0024] | 0.50 to 0.51 | 2961 | exploratory |
