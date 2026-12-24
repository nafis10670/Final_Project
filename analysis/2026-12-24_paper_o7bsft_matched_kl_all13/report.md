# Matched-KL and matched-reward comparison

**Robustness check: every saved checkpoint, extra ones included (P65). Not the primary verdict.**

Primary metric: cosine_distance_v1; delta = 0.018; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r1 | +0.0137 | 0.0025 | [+0.0094, +0.0177] | 0.00 to 2.68 | 5042 | robustness, all checkpoints: H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4 | +0.0135 | 0.0029 | [+0.0088, +0.0183] | 0.00 to 2.68 | 5042 | robustness, all checkpoints: inconclusive |
| kl | cosine_distance_v1 | r16 | +0.0162 | 0.0029 | [+0.0114, +0.0208] | 0.00 to 2.68 | 5042 | robustness, all checkpoints: inconclusive |
| kl | cosine_distance_v1 | r64 | +0.0149 | 0.0021 | [+0.0115, +0.0182] | 0.00 to 2.68 | 5042 | robustness, all checkpoints: inconclusive |
| kl | vendi_v1 | r1 | +0.1542 | 0.0268 | [+0.1095, +0.1975] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r4 | +0.1309 | 0.0317 | [+0.0795, +0.1837] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r16 | +0.1801 | 0.0316 | [+0.1287, +0.2317] | 0.00 to 2.68 | 5042 | exploratory |
| kl | vendi_v1 | r64 | +0.1600 | 0.0254 | [+0.1187, +0.2022] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r1 | +0.0043 | 0.0013 | [+0.0020, +0.0063] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r4 | +0.0030 | 0.0017 | [+0.0000, +0.0058] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r16 | +0.0039 | 0.0012 | [+0.0019, +0.0058] | 0.00 to 2.68 | 5042 | exploratory |
| kl | ead_v1 | r64 | +0.0057 | 0.0010 | [+0.0039, +0.0074] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r1 | +0.0075 | 0.0019 | [+0.0043, +0.0105] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r4 | +0.0069 | 0.0025 | [+0.0028, +0.0111] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r16 | +0.0082 | 0.0020 | [+0.0047, +0.0114] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct1_v1 | r64 | +0.0089 | 0.0012 | [+0.0067, +0.0108] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r1 | +0.0082 | 0.0016 | [+0.0056, +0.0107] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r4 | +0.0059 | 0.0024 | [+0.0018, +0.0097] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r16 | +0.0076 | 0.0018 | [+0.0045, +0.0104] | 0.00 to 2.68 | 5042 | exploratory |
| kl | distinct2_v1 | r64 | +0.0094 | 0.0013 | [+0.0071, +0.0113] | 0.00 to 2.68 | 5042 | exploratory |
| win_rate | cosine_distance_v1 | r1 | -0.0016 | 0.0022 | [-0.0054, +0.0020] | 0.50 to 0.65 | 3424 | exploratory |
| win_rate | cosine_distance_v1 | r4 | +0.0000 | 0.0024 | [-0.0038, +0.0040] | 0.50 to 0.65 | 3288 | exploratory |
| win_rate | cosine_distance_v1 | r16 | -0.0004 | 0.0021 | [-0.0039, +0.0031] | 0.50 to 0.65 | 3304 | exploratory |
| win_rate | cosine_distance_v1 | r64 | -0.0009 | 0.0018 | [-0.0038, +0.0019] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | vendi_v1 | r1 | -0.0027 | 0.0232 | [-0.0417, +0.0334] | 0.50 to 0.65 | 3424 | exploratory |
| win_rate | vendi_v1 | r4 | +0.0008 | 0.0261 | [-0.0429, +0.0433] | 0.50 to 0.65 | 3288 | exploratory |
| win_rate | vendi_v1 | r16 | +0.0135 | 0.0230 | [-0.0253, +0.0509] | 0.50 to 0.65 | 3304 | exploratory |
| win_rate | vendi_v1 | r64 | +0.0037 | 0.0196 | [-0.0289, +0.0353] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | ead_v1 | r1 | +0.0005 | 0.0011 | [-0.0014, +0.0023] | 0.50 to 0.65 | 3424 | exploratory |
| win_rate | ead_v1 | r4 | -0.0001 | 0.0012 | [-0.0021, +0.0018] | 0.50 to 0.65 | 3288 | exploratory |
| win_rate | ead_v1 | r16 | +0.0002 | 0.0009 | [-0.0014, +0.0017] | 0.50 to 0.65 | 3304 | exploratory |
| win_rate | ead_v1 | r64 | +0.0019 | 0.0008 | [+0.0006, +0.0031] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | distinct1_v1 | r1 | -0.0013 | 0.0015 | [-0.0037, +0.0011] | 0.50 to 0.65 | 3424 | exploratory |
| win_rate | distinct1_v1 | r4 | -0.0006 | 0.0018 | [-0.0035, +0.0024] | 0.50 to 0.65 | 3288 | exploratory |
| win_rate | distinct1_v1 | r16 | -0.0013 | 0.0015 | [-0.0037, +0.0012] | 0.50 to 0.65 | 3304 | exploratory |
| win_rate | distinct1_v1 | r64 | -0.0003 | 0.0010 | [-0.0020, +0.0014] | 0.50 to 0.65 | 3297 | exploratory |
| win_rate | distinct2_v1 | r1 | +0.0001 | 0.0013 | [-0.0021, +0.0022] | 0.50 to 0.65 | 3424 | exploratory |
| win_rate | distinct2_v1 | r4 | -0.0006 | 0.0017 | [-0.0033, +0.0021] | 0.50 to 0.65 | 3288 | exploratory |
| win_rate | distinct2_v1 | r16 | -0.0006 | 0.0013 | [-0.0028, +0.0016] | 0.50 to 0.65 | 3304 | exploratory |
| win_rate | distinct2_v1 | r64 | +0.0012 | 0.0010 | [-0.0004, +0.0028] | 0.50 to 0.65 | 3297 | exploratory |
