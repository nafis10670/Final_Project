# Primary-metric selection (D8) and delta noise

Full fine-tuning runs: o1bsft_full_b0.1_s0_9a60ea, o1bsft_full_b0.1_s1_b5cc9c, o1bsft_full_b0.1_s2_9ce8b6; 200 prompts; 10000 hierarchical bootstrap resamples (seed 0).

**Primary metric: cosine_distance_v1**

| Metric | Step 0 | Final (by seed) | Mean drop | Drop SE | Score |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.4009 | 0.3024, 0.2964, 0.3047 | 0.0998 | 0.0044 | 22.90 |
| vendi_v1 | 4.8157 | 3.6835, 3.6222, 3.7303 | 1.1370 | 0.0569 | 19.98 |
| ead_v1 | 0.8630 | 0.8538, 0.8529, 0.8542 | 0.0094 | 0.0014 | 6.85 |
| distinct1_v1 | 0.4305 | 0.3762, 0.3742, 0.3814 | 0.0532 | 0.0029 | 18.12 |
| distinct2_v1 | 0.8357 | 0.8006, 0.7972, 0.8026 | 0.0355 | 0.0022 | 16.52 |

## Noise numbers for delta (full fine-tuning, final checkpoint)

| Metric | Seed SD | Final SE | Arm-difference SE | Min delta (90%) | Min delta (95%) |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.0043 | 0.0062 | 0.0087 | 0.0143 | 0.0171 |
| vendi_v1 | 0.0542 | 0.0747 | 0.1057 | 0.1739 | 0.2072 |
| ead_v1 | 0.0007 | 0.0023 | 0.0032 | 0.0053 | 0.0063 |
| distinct1_v1 | 0.0037 | 0.0040 | 0.0056 | 0.0092 | 0.0110 |
| distinct2_v1 | 0.0027 | 0.0032 | 0.0045 | 0.0074 | 0.0088 |
