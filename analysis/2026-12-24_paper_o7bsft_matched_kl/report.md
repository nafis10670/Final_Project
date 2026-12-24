# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.018; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r1 | +0.0166 | 0.0027 | [+0.0120, +0.0209] | 0.00 to 2.68 | 5042 | inconclusive |
| kl | cosine_distance_v1 | r4 | +0.0189 | 0.0036 | [+0.0129, +0.0249] | 0.00 to 2.68 | 5042 | inconclusive |
| kl | cosine_distance_v1 | r16 | +0.0199 | 0.0036 | [+0.0139, +0.0258] | 0.00 to 2.68 | 5042 | inconclusive |
| kl | cosine_distance_v1 | r64 | +0.0158 | 0.0022 | [+0.0121, +0.0194] | 0.00 to 2.68 | 5042 | inconclusive |
| kl | vendi_v1 | r1 | +0.1931 | 0.0300 | [+0.1435, +0.2419] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r4 | +0.1932 | 0.0354 | [+0.1344, +0.2500] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r16 | +0.2199 | 0.0387 | [+0.1561, +0.2829] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r64 | +0.1708 | 0.0273 | [+0.1266, +0.2163] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r1 | +0.0053 | 0.0015 | [+0.0027, +0.0075] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r4 | +0.0045 | 0.0013 | [+0.0024, +0.0065] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r16 | +0.0051 | 0.0016 | [+0.0022, +0.0077] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r64 | +0.0062 | 0.0014 | [+0.0038, +0.0085] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r1 | +0.0089 | 0.0019 | [+0.0056, +0.0119] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r4 | +0.0096 | 0.0016 | [+0.0068, +0.0121] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r16 | +0.0097 | 0.0024 | [+0.0054, +0.0135] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r64 | +0.0099 | 0.0017 | [+0.0071, +0.0126] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r1 | +0.0099 | 0.0017 | [+0.0071, +0.0126] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r4 | +0.0093 | 0.0016 | [+0.0067, +0.0118] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r16 | +0.0092 | 0.0023 | [+0.0053, +0.0128] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r64 | +0.0102 | 0.0017 | [+0.0074, +0.0129] | 0.00 to 2.68 | 5042 | exploratory |
| win_rate | cosine_distance_v1 | r1 | -0.0068 | 0.0030 | [-0.0113, -0.0014] | 0.50 to 0.65 | 4097 | exploratory |
| win_rate | cosine_distance_v1 | r4 | -0.0035 | 0.0037 | [-0.0094, +0.0028] | 0.50 to 0.65 | 3289 | exploratory |
| win_rate | cosine_distance_v1 | r16 | -0.0040 | 0.0030 | [-0.0088, +0.0011] | 0.50 to 0.65 | 3376 | exploratory |
| win_rate | cosine_distance_v1 | r64 | -0.0020 | 0.0023 | [-0.0057, +0.0017] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | vendi_v1 | r1 | -0.0426 | 0.0316 | [-0.0907, +0.0120] | 0.50 to 0.65 | 4097 | exploratory |
| win_rate | vendi_v1 | r4 | -0.0300 | 0.0328 | [-0.0827, +0.0241] | 0.50 to 0.65 | 3289 | exploratory |
| win_rate | vendi_v1 | r16 | -0.0208 | 0.0318 | [-0.0700, +0.0350] | 0.50 to 0.65 | 3376 | exploratory |
| win_rate | vendi_v1 | r64 | -0.0063 | 0.0264 | [-0.0498, +0.0372] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | ead_v1 | r1 | +0.0008 | 0.0012 | [-0.0012, +0.0026] | 0.50 to 0.65 | 4097 | exploratory |
| win_rate | ead_v1 | r4 | -0.0004 | 0.0012 | [-0.0024, +0.0016] | 0.50 to 0.65 | 3289 | exploratory |
| win_rate | ead_v1 | r16 | +0.0007 | 0.0014 | [-0.0017, +0.0030] | 0.50 to 0.65 | 3376 | exploratory |
| win_rate | ead_v1 | r64 | +0.0020 | 0.0012 | [-0.0000, +0.0039] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | distinct1_v1 | r1 | -0.0043 | 0.0017 | [-0.0069, -0.0012] | 0.50 to 0.65 | 4097 | exploratory |
| win_rate | distinct1_v1 | r4 | -0.0030 | 0.0018 | [-0.0057, +0.0000] | 0.50 to 0.65 | 3289 | exploratory |
| win_rate | distinct1_v1 | r16 | -0.0030 | 0.0021 | [-0.0063, +0.0006] | 0.50 to 0.65 | 3376 | exploratory |
| win_rate | distinct1_v1 | r64 | +0.0001 | 0.0016 | [-0.0027, +0.0027] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | distinct2_v1 | r1 | -0.0012 | 0.0014 | [-0.0035, +0.0011] | 0.50 to 0.65 | 4097 | exploratory |
| win_rate | distinct2_v1 | r4 | -0.0020 | 0.0016 | [-0.0046, +0.0007] | 0.50 to 0.65 | 3289 | exploratory |
| win_rate | distinct2_v1 | r16 | -0.0012 | 0.0016 | [-0.0037, +0.0014] | 0.50 to 0.65 | 3376 | exploratory |
| win_rate | distinct2_v1 | r64 | +0.0012 | 0.0015 | [-0.0013, +0.0036] | 0.50 to 0.65 | 3297 | exploratory |
