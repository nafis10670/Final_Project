# Primary-metric selection (D8) and delta noise

Full fine-tuning runs: q1.5b_full_b0.1_s0_d6d4fb, q1.5b_full_b0.1_s1_1b9d7e, q1.5b_full_b0.1_s2_61676e; 200 prompts; 10000 hierarchical bootstrap resamples (seed 0).

**Primary metric: cosine_distance_v1**

| Metric | Step 0 | Final (by seed) | Mean drop | Drop SE | Score |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.3218 | 0.2407, 0.2377, 0.2363 | 0.0836 | 0.0046 | 18.37 |
| vendi_v1 | 3.7204 | 3.0347, 2.9819, 2.9906 | 0.7180 | 0.0471 | 15.25 |
| ead_v1 | 0.7995 | 0.8101, 0.8070, 0.8077 | -0.0088 | 0.0029 | -3.04 |
| distinct1_v1 | 0.3579 | 0.3394, 0.3356, 0.3315 | 0.0225 | 0.0031 | 7.33 |
| distinct2_v1 | 0.7485 | nan, nan, 0.7427 | nan | nan | nan |

## Noise numbers for delta (full fine-tuning, final checkpoint)

| Metric | Seed SD | Final SE | Arm-difference SE | Min delta (90%) | Min delta (95%) |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.0023 | 0.0052 | 0.0074 | 0.0122 | 0.0145 |
| vendi_v1 | 0.0283 | 0.0604 | 0.0854 | 0.1404 | 0.1673 |
| ead_v1 | 0.0017 | 0.0039 | 0.0055 | 0.0091 | 0.0108 |
| distinct1_v1 | 0.0040 | 0.0039 | 0.0055 | 0.0090 | 0.0107 |
| distinct2_v1 | nan | nan | nan | nan | nan |
