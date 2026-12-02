# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.02; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r1 | +0.0105 | 0.0024 | [+0.0066, +0.0145] | 0.00 to 4.05 | 3815 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4 | +0.0158 | 0.0041 | [+0.0093, +0.0228] | 0.00 to 4.05 | 3815 | inconclusive |
| kl | cosine_distance_v1 | r16 | +0.0127 | 0.0024 | [+0.0087, +0.0166] | 0.00 to 4.05 | 3815 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r64 | +0.0144 | 0.0028 | [+0.0098, +0.0191] | 0.00 to 4.05 | 3815 | H0 supported (equivalent) |
| kl | vendi_v1 | r1 | +0.1214 | 0.0302 | [+0.0722, +0.1707] | 0.00 to 4.05 | 3815 | exploratory |
| kl | vendi_v1 | r4 | +0.1839 | 0.0471 | [+0.1101, +0.2630] | 0.00 to 4.05 | 3815 | exploratory |
| kl | vendi_v1 | r16 | +0.1374 | 0.0311 | [+0.0857, +0.1880] | 0.00 to 4.05 | 3815 | exploratory |
| kl | vendi_v1 | r64 | +0.1636 | 0.0352 | [+0.1067, +0.2221] | 0.00 to 4.05 | 3815 | exploratory |
| kl | ead_v1 | r1 | +0.0016 | 0.0009 | [+0.0001, +0.0030] | 0.00 to 4.05 | 3815 | exploratory |
| kl | ead_v1 | r4 | -0.0001 | 0.0011 | [-0.0019, +0.0017] | 0.00 to 4.05 | 3815 | exploratory |
| kl | ead_v1 | r16 | +0.0003 | 0.0010 | [-0.0014, +0.0019] | 0.00 to 4.05 | 3815 | exploratory |
| kl | ead_v1 | r64 | +0.0007 | 0.0011 | [-0.0012, +0.0025] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct1_v1 | r1 | +0.0035 | 0.0019 | [+0.0004, +0.0065] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct1_v1 | r4 | +0.0041 | 0.0019 | [+0.0010, +0.0074] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct1_v1 | r16 | +0.0046 | 0.0017 | [+0.0019, +0.0074] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct1_v1 | r64 | +0.0049 | 0.0018 | [+0.0021, +0.0078] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct2_v1 | r1 | +0.0035 | 0.0013 | [+0.0014, +0.0056] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct2_v1 | r4 | +0.0030 | 0.0015 | [+0.0006, +0.0054] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct2_v1 | r16 | +0.0032 | 0.0013 | [+0.0010, +0.0053] | 0.00 to 4.05 | 3815 | exploratory |
| kl | distinct2_v1 | r64 | +0.0039 | 0.0015 | [+0.0014, +0.0062] | 0.00 to 4.05 | 3815 | exploratory |
| win_rate | cosine_distance_v1 | r1 | +0.0035 | 0.0035 | [-0.0025, +0.0088] | 0.50 to 0.59 | 4337 | exploratory |
| win_rate | cosine_distance_v1 | r4 | +0.0078 | 0.0045 | [+0.0002, +0.0148] | 0.50 to 0.59 | 4833 | exploratory |
| win_rate | cosine_distance_v1 | r16 | +0.0078 | 0.0040 | [+0.0014, +0.0145] | 0.50 to 0.59 | 4796 | exploratory |
| win_rate | cosine_distance_v1 | r64 | +0.0072 | 0.0036 | [+0.0011, +0.0129] | 0.50 to 0.59 | 4745 | exploratory |
| win_rate | vendi_v1 | r1 | +0.0423 | 0.0382 | [-0.0248, +0.0998] | 0.50 to 0.59 | 4337 | exploratory |
| win_rate | vendi_v1 | r4 | +0.0953 | 0.0499 | [+0.0088, +0.1730] | 0.50 to 0.59 | 4833 | exploratory |
| win_rate | vendi_v1 | r16 | +0.0837 | 0.0474 | [+0.0048, +0.1608] | 0.50 to 0.59 | 4796 | exploratory |
| win_rate | vendi_v1 | r64 | +0.0832 | 0.0390 | [+0.0150, +0.1434] | 0.50 to 0.59 | 4745 | exploratory |
| win_rate | ead_v1 | r1 | +0.0009 | 0.0008 | [-0.0005, +0.0021] | 0.50 to 0.59 | 4337 | exploratory |
| win_rate | ead_v1 | r4 | -0.0005 | 0.0009 | [-0.0020, +0.0011] | 0.50 to 0.59 | 4833 | exploratory |
| win_rate | ead_v1 | r16 | +0.0001 | 0.0009 | [-0.0014, +0.0014] | 0.50 to 0.59 | 4796 | exploratory |
| win_rate | ead_v1 | r64 | +0.0003 | 0.0009 | [-0.0012, +0.0017] | 0.50 to 0.59 | 4745 | exploratory |
| win_rate | distinct1_v1 | r1 | -0.0004 | 0.0024 | [-0.0043, +0.0035] | 0.50 to 0.59 | 4337 | exploratory |
| win_rate | distinct1_v1 | r4 | +0.0001 | 0.0027 | [-0.0044, +0.0045] | 0.50 to 0.59 | 4833 | exploratory |
| win_rate | distinct1_v1 | r16 | +0.0020 | 0.0029 | [-0.0027, +0.0068] | 0.50 to 0.59 | 4796 | exploratory |
| win_rate | distinct1_v1 | r64 | +0.0017 | 0.0023 | [-0.0022, +0.0053] | 0.50 to 0.59 | 4745 | exploratory |
| win_rate | distinct2_v1 | r1 | +0.0010 | 0.0014 | [-0.0013, +0.0034] | 0.50 to 0.59 | 4337 | exploratory |
| win_rate | distinct2_v1 | r4 | +0.0005 | 0.0016 | [-0.0021, +0.0031] | 0.50 to 0.59 | 4833 | exploratory |
| win_rate | distinct2_v1 | r16 | +0.0016 | 0.0015 | [-0.0008, +0.0040] | 0.50 to 0.59 | 4796 | exploratory |
| win_rate | distinct2_v1 | r64 | +0.0017 | 0.0013 | [-0.0005, +0.0038] | 0.50 to 0.59 | 4745 | exploratory |
