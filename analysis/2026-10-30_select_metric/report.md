# Primary-metric selection (D8) and delta noise

Full fine-tuning runs: full_b0.1_s0_be13d0, full_b0.1_s1_93d2d1, full_b0.1_s2_0980e9; 200 prompts; 10000 hierarchical bootstrap resamples (seed 0).

**Primary metric: cosine_distance_v1**

| Metric | Step 0 | Final (by seed) | Mean drop | Drop SE | Score |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.3851 | 0.3121, 0.3106, 0.3026 | 0.0767 | 0.0040 | 19.24 |
| vendi_v1 | 4.6203 | 3.8427, 3.8266, 3.7145 | 0.8257 | 0.0491 | 16.83 |
| ead_v1 | 0.8586 | 0.8555, 0.8521, 0.8526 | 0.0052 | 0.0014 | 3.69 |
| distinct1_v1 | 0.3979 | 0.3770, 0.3749, 0.3737 | 0.0227 | 0.0018 | 12.78 |
| distinct2_v1 | 0.8217 | 0.8047, 0.8004, 0.8006 | 0.0198 | 0.0019 | 10.62 |

## Noise numbers for delta (full fine-tuning, final checkpoint)

| Metric | Seed SD | Final SE | Arm-difference SE | Min delta (90%) | Min delta (95%) |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.0051 | 0.0059 | 0.0083 | 0.0137 | 0.0164 |
| vendi_v1 | 0.0698 | 0.0752 | 0.1063 | 0.1748 | 0.2083 |
| ead_v1 | 0.0018 | 0.0026 | 0.0037 | 0.0061 | 0.0073 |
| distinct1_v1 | 0.0017 | 0.0034 | 0.0048 | 0.0078 | 0.0093 |
| distinct2_v1 | 0.0025 | 0.0030 | 0.0042 | 0.0070 | 0.0083 |
