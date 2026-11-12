# Matched-KL and matched-reward comparison

Primary metric: cosine_distance_v1; delta = 0.0167; interval level 0.9; 10000 hierarchical bootstrap resamples (seed 0, prompts drawn shared); 50 grid points.

| Axis | Metric | Arm | D | SE | Interval | Grid | Partial resamples | Verdict |
|---|---|---|---|---|---|---|---|---|
| kl | cosine_distance_v1 | r1 | +0.0020 | 0.0018 | [-0.0010, +0.0050] | 0.00 to 17.01 | 3239 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r4 | -0.0034 | 0.0016 | [-0.0062, -0.0008] | 0.00 to 13.03 | 3253 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r16 | -0.0051 | 0.0023 | [-0.0089, -0.0014] | 0.00 to 9.00 | 3766 | H0 supported (equivalent) |
| kl | cosine_distance_v1 | r64 | -0.0062 | 0.0021 | [-0.0096, -0.0028] | 0.00 to 7.57 | 4446 | H0 supported (equivalent) |
| kl | vendi_v1 | r1 | +0.0179 | 0.0205 | [-0.0165, +0.0503] | 0.00 to 17.01 | 3239 | exploratory |
| kl | vendi_v1 | r4 | -0.0364 | 0.0198 | [-0.0694, -0.0047] | 0.00 to 13.03 | 3253 | exploratory |
| kl | vendi_v1 | r16 | -0.0530 | 0.0243 | [-0.0934, -0.0139] | 0.00 to 9.00 | 3766 | exploratory |
| kl | vendi_v1 | r64 | -0.0695 | 0.0215 | [-0.1055, -0.0346] | 0.00 to 7.57 | 4446 | exploratory |
| kl | ead_v1 | r1 | +0.0037 | 0.0018 | [+0.0006, +0.0067] | 0.00 to 17.01 | 3239 | exploratory |
| kl | ead_v1 | r4 | +0.0026 | 0.0020 | [-0.0005, +0.0061] | 0.00 to 13.03 | 3253 | exploratory |
| kl | ead_v1 | r16 | -0.0001 | 0.0022 | [-0.0034, +0.0037] | 0.00 to 9.00 | 3766 | exploratory |
| kl | ead_v1 | r64 | -0.0016 | 0.0022 | [-0.0050, +0.0021] | 0.00 to 7.57 | 4446 | exploratory |
| kl | distinct1_v1 | r1 | +0.0058 | 0.0018 | [+0.0028, +0.0087] | 0.00 to 17.01 | 3239 | exploratory |
| kl | distinct1_v1 | r4 | +0.0066 | 0.0017 | [+0.0039, +0.0095] | 0.00 to 13.03 | 3253 | exploratory |
| kl | distinct1_v1 | r16 | +0.0030 | 0.0018 | [-0.0003, +0.0058] | 0.00 to 9.00 | 3766 | exploratory |
| kl | distinct1_v1 | r64 | +0.0014 | 0.0017 | [-0.0017, +0.0040] | 0.00 to 7.57 | 4446 | exploratory |
| kl | distinct2_v1 | r1 | +0.0067 | 0.0015 | [+0.0042, +0.0090] | 0.00 to 17.01 | 3239 | exploratory |
| kl | distinct2_v1 | r4 | +0.0055 | 0.0019 | [+0.0024, +0.0087] | 0.00 to 13.03 | 3253 | exploratory |
| kl | distinct2_v1 | r16 | +0.0013 | 0.0016 | [-0.0013, +0.0037] | 0.00 to 9.00 | 3766 | exploratory |
| kl | distinct2_v1 | r64 | -0.0013 | 0.0018 | [-0.0044, +0.0014] | 0.00 to 7.57 | 4446 | exploratory |
| win_rate | cosine_distance_v1 | r1 | +0.0007 | 0.0081 | [-0.0129, +0.0136] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | cosine_distance_v1 | r4 | +0.0033 | 0.0085 | [-0.0106, +0.0175] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | cosine_distance_v1 | r16 | +0.0039 | 0.0081 | [-0.0097, +0.0166] | 0.50 to 0.57 | 4899 | exploratory |
| win_rate | cosine_distance_v1 | r64 | +0.0097 | 0.0083 | [-0.0044, +0.0228] | 0.50 to 0.57 | 4623 | exploratory |
| win_rate | vendi_v1 | r1 | -0.0073 | 0.0655 | [-0.1164, +0.0979] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | vendi_v1 | r4 | +0.0126 | 0.0704 | [-0.0999, +0.1311] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | vendi_v1 | r16 | +0.0185 | 0.0666 | [-0.0935, +0.1234] | 0.50 to 0.57 | 4899 | exploratory |
| win_rate | vendi_v1 | r64 | +0.0613 | 0.0681 | [-0.0509, +0.1718] | 0.50 to 0.57 | 4623 | exploratory |
| win_rate | ead_v1 | r1 | -0.0055 | 0.0037 | [-0.0110, +0.0013] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | ead_v1 | r4 | -0.0039 | 0.0030 | [-0.0079, +0.0017] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | ead_v1 | r16 | -0.0026 | 0.0028 | [-0.0065, +0.0026] | 0.50 to 0.57 | 4899 | exploratory |
| win_rate | ead_v1 | r64 | -0.0048 | 0.0027 | [-0.0088, +0.0001] | 0.50 to 0.57 | 4623 | exploratory |
| win_rate | distinct1_v1 | r1 | -0.0051 | 0.0026 | [-0.0085, -0.0001] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | distinct1_v1 | r4 | -0.0005 | 0.0029 | [-0.0038, +0.0056] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | distinct1_v1 | r16 | -0.0010 | 0.0031 | [-0.0052, +0.0048] | 0.50 to 0.57 | 4899 | exploratory |
| win_rate | distinct1_v1 | r64 | -0.0003 | 0.0029 | [-0.0042, +0.0054] | 0.50 to 0.57 | 4623 | exploratory |
| win_rate | distinct2_v1 | r1 | -0.0058 | 0.0031 | [-0.0100, +0.0001] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | distinct2_v1 | r4 | -0.0028 | 0.0028 | [-0.0062, +0.0031] | 0.50 to 0.55 | 3212 | exploratory |
| win_rate | distinct2_v1 | r16 | -0.0022 | 0.0029 | [-0.0062, +0.0035] | 0.50 to 0.57 | 4899 | exploratory |
| win_rate | distinct2_v1 | r64 | -0.0041 | 0.0025 | [-0.0072, +0.0009] | 0.50 to 0.57 | 4623 | exploratory |
