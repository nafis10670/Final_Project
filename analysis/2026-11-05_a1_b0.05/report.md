# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r64_b0.05 | -0.0021 | 0.0034 | [-0.0075, +0.0036] | 0.00 to 22.38 | 3809 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4_b0.05 | +0.0005 | 0.0036 | [-0.0055, +0.0063] | 0.00 to 29.75 | 3475 | H0 supported (equivalent) |
| kl | vendi_v1 | r64_b0.05 | -0.0253 | 0.0396 | [-0.0891, +0.0401] | 0.00 to 22.38 | 3809 | exploratory |
| kl | vendi_v1 | r4_b0.05 | -0.0054 | 0.0408 | [-0.0727, +0.0604] | 0.00 to 29.75 | 3475 | exploratory |
| kl | ead_v1 | r64_b0.05 | -0.0030 | 0.0014 | [-0.0052, -0.0008] | 0.00 to 22.38 | 3809 | exploratory |
| kl | ead_v1 | r4_b0.05 | +0.0000 | 0.0008 | [-0.0014, +0.0013] | 0.00 to 29.75 | 3475 | exploratory |
| kl | distinct1_v1 | r64_b0.05 | -0.0020 | 0.0020 | [-0.0052, +0.0012] | 0.00 to 22.38 | 3809 | exploratory |
| kl | distinct1_v1 | r4_b0.05 | +0.0008 | 0.0017 | [-0.0022, +0.0035] | 0.00 to 29.75 | 3475 | exploratory |
| kl | distinct2_v1 | r64_b0.05 | -0.0037 | 0.0024 | [-0.0075, +0.0002] | 0.00 to 22.38 | 3809 | exploratory |
| kl | distinct2_v1 | r4_b0.05 | +0.0002 | 0.0015 | [-0.0025, +0.0025] | 0.00 to 29.75 | 3475 | exploratory |
| win_rate | cosine_distance_v1 | r64_b0.05 | +0.0044 | 0.0103 | [-0.0123, +0.0217] | 0.50 to 0.58 | 3587 | exploratory |
| win_rate | cosine_distance_v1 | r4_b0.05 | +0.0072 | 0.0104 | [-0.0103, +0.0241] | 0.50 to 0.57 | 3409 | exploratory |
| win_rate | vendi_v1 | r64_b0.05 | +0.0583 | 0.1117 | [-0.1232, +0.2466] | 0.50 to 0.58 | 3587 | exploratory |
| win_rate | vendi_v1 | r4_b0.05 | +0.0856 | 0.1091 | [-0.0997, +0.2620] | 0.50 to 0.57 | 3409 | exploratory |
| win_rate | ead_v1 | r64_b0.05 | +0.0007 | 0.0013 | [-0.0013, +0.0029] | 0.50 to 0.58 | 3587 | exploratory |
| win_rate | ead_v1 | r4_b0.05 | +0.0006 | 0.0013 | [-0.0015, +0.0029] | 0.50 to 0.57 | 3409 | exploratory |
| win_rate | distinct1_v1 | r64_b0.05 | +0.0003 | 0.0027 | [-0.0039, +0.0051] | 0.50 to 0.58 | 3587 | exploratory |
| win_rate | distinct1_v1 | r4_b0.05 | +0.0015 | 0.0036 | [-0.0047, +0.0071] | 0.50 to 0.57 | 3409 | exploratory |
| win_rate | distinct2_v1 | r64_b0.05 | +0.0003 | 0.0020 | [-0.0027, +0.0039] | 0.50 to 0.58 | 3587 | exploratory |
| win_rate | distinct2_v1 | r4_b0.05 | +0.0016 | 0.0026 | [-0.0025, +0.0060] | 0.50 to 0.57 | 3409 | exploratory |
