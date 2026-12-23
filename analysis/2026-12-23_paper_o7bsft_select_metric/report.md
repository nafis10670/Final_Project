# Primary-metric selection (D8) and delta noise

Full fine-tuning runs: o7bsft_full_b0.1_s0_b85f26, o7bsft_full_b0.1_s1_b5ae4c, o7bsft_full_b0.1_s2_87c916; 200 prompts; 10000 hierarchical bootstrap resamples (seed 0).

**Primary metric: cosine_distance_v1**

| Metric | Step 0 | Final (by seed) | Mean drop | Drop SE | Score |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.3469 | 0.2563, 0.2579, 0.2563 | 0.0901 | 0.0040 | 22.61 |
| vendi_v1 | 4.0492 | 3.1175, 3.1344, 3.1428 | 0.9176 | 0.0454 | 20.23 |
| ead_v1 | 0.8199 | 0.7988, 0.8008, 0.8002 | 0.0200 | 0.0018 | 11.39 |
| distinct1_v1 | 0.3776 | 0.3289, 0.3281, 0.3293 | 0.0488 | 0.0024 | 20.12 |
| distinct2_v1 | 0.7742 | 0.7322, 0.7300, 0.7307 | 0.0432 | 0.0022 | 19.98 |

## Noise numbers for delta (full fine-tuning, final checkpoint)

| Metric | Seed SD | Final SE | Arm-difference SE | Min delta (90%) | Min delta (95%) |
|---|---|---|---|---|---|
| cosine_distance_v1 | 0.0009 | 0.0060 | 0.0084 | 0.0139 | 0.0165 |
| vendi_v1 | 0.0129 | 0.0668 | 0.0945 | 0.1554 | 0.1851 |
| ead_v1 | 0.0010 | 0.0032 | 0.0046 | 0.0075 | 0.0089 |
| distinct1_v1 | 0.0006 | 0.0041 | 0.0058 | 0.0095 | 0.0114 |
| distinct2_v1 | 0.0011 | 0.0039 | 0.0055 | 0.0091 | 0.0109 |
