# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.015; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r1 | +0.0039 | 0.0017 | [+0.0011, +0.0066] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4 | +0.0058 | 0.0031 | [+0.0009, +0.0109] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16 | +0.0040 | 0.0021 | [+0.0004, +0.0074] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r64 | +0.0067 | 0.0019 | [+0.0034, +0.0098] | 0.00 to 7.00 | 4172 | H0 supported (equivalent) |
| kl | vendi_v1 | r1 | +0.0445 | 0.0203 | [+0.0100, +0.0762] | 0.00 to 7.00 | 4172 | exploratory |
| kl | vendi_v1 | r4 | +0.0623 | 0.0413 | [-0.0052, +0.1305] | 0.00 to 7.00 | 4172 | exploratory |
| kl | vendi_v1 | r16 | +0.0379 | 0.0276 | [-0.0084, +0.0824] | 0.00 to 7.00 | 4172 | exploratory |
| kl | vendi_v1 | r64 | +0.0758 | 0.0228 | [+0.0363, +0.1115] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r1 | +0.0008 | 0.0010 | [-0.0008, +0.0024] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r4 | +0.0006 | 0.0012 | [-0.0014, +0.0025] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r16 | +0.0005 | 0.0014 | [-0.0018, +0.0027] | 0.00 to 7.00 | 4172 | exploratory |
| kl | ead_v1 | r64 | +0.0006 | 0.0014 | [-0.0017, +0.0029] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r1 | -0.0008 | 0.0017 | [-0.0037, +0.0018] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r4 | -0.0030 | 0.0025 | [-0.0073, +0.0008] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r16 | -0.0022 | 0.0018 | [-0.0055, +0.0006] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct1_v1 | r64 | -0.0019 | 0.0016 | [-0.0046, +0.0007] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r1 | -0.0001 | 0.0014 | [-0.0027, +0.0020] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r4 | -0.0012 | 0.0022 | [-0.0051, +0.0023] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r16 | -0.0011 | 0.0019 | [-0.0045, +0.0018] | 0.00 to 7.00 | 4172 | exploratory |
| kl | distinct2_v1 | r64 | -0.0012 | 0.0020 | [-0.0045, +0.0021] | 0.00 to 7.00 | 4172 | exploratory |
| win_rate | cosine_distance_v1 | r1 | +0.0047 | 0.0055 | [-0.0043, +0.0138] | 0.50 to 0.54 | 3283 | exploratory |
| win_rate | cosine_distance_v1 | r4 | -0.0048 | 0.0056 | [-0.0138, +0.0046] | 0.50 to 0.54 | 2927 | exploratory |
| win_rate | cosine_distance_v1 | r16 | +0.0016 | 0.0074 | [-0.0113, +0.0128] | 0.50 to 0.55 | 3459 | exploratory |
| win_rate | cosine_distance_v1 | r64 | +0.0020 | 0.0063 | [-0.0090, +0.0116] | 0.50 to 0.55 | 3414 | exploratory |
| win_rate | vendi_v1 | r1 | +0.0533 | 0.0593 | [-0.0420, +0.1499] | 0.50 to 0.54 | 3283 | exploratory |
| win_rate | vendi_v1 | r4 | -0.0479 | 0.0580 | [-0.1416, +0.0478] | 0.50 to 0.54 | 2927 | exploratory |
| win_rate | vendi_v1 | r16 | +0.0150 | 0.0712 | [-0.1128, +0.1200] | 0.50 to 0.55 | 3459 | exploratory |
| win_rate | vendi_v1 | r64 | +0.0276 | 0.0637 | [-0.0849, +0.1232] | 0.50 to 0.55 | 3414 | exploratory |
| win_rate | ead_v1 | r1 | +0.0001 | 0.0013 | [-0.0019, +0.0024] | 0.50 to 0.54 | 3283 | exploratory |
| win_rate | ead_v1 | r4 | +0.0021 | 0.0016 | [-0.0006, +0.0046] | 0.50 to 0.54 | 2927 | exploratory |
| win_rate | ead_v1 | r16 | +0.0015 | 0.0014 | [-0.0006, +0.0038] | 0.50 to 0.55 | 3459 | exploratory |
| win_rate | ead_v1 | r64 | +0.0013 | 0.0013 | [-0.0007, +0.0036] | 0.50 to 0.55 | 3414 | exploratory |
| win_rate | distinct1_v1 | r1 | -0.0001 | 0.0020 | [-0.0032, +0.0033] | 0.50 to 0.54 | 3283 | exploratory |
| win_rate | distinct1_v1 | r4 | -0.0003 | 0.0022 | [-0.0041, +0.0032] | 0.50 to 0.54 | 2927 | exploratory |
| win_rate | distinct1_v1 | r16 | +0.0007 | 0.0023 | [-0.0032, +0.0041] | 0.50 to 0.55 | 3459 | exploratory |
| win_rate | distinct1_v1 | r64 | -0.0000 | 0.0019 | [-0.0031, +0.0031] | 0.50 to 0.55 | 3414 | exploratory |
| win_rate | distinct2_v1 | r1 | -0.0008 | 0.0013 | [-0.0028, +0.0015] | 0.50 to 0.54 | 3283 | exploratory |
| win_rate | distinct2_v1 | r4 | -0.0003 | 0.0015 | [-0.0029, +0.0019] | 0.50 to 0.54 | 2927 | exploratory |
| win_rate | distinct2_v1 | r16 | +0.0004 | 0.0014 | [-0.0021, +0.0026] | 0.50 to 0.55 | 3459 | exploratory |
| win_rate | distinct2_v1 | r64 | -0.0001 | 0.0014 | [-0.0025, +0.0021] | 0.50 to 0.55 | 3414 | exploratory |
