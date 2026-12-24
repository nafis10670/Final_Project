# cosine_distance_v2 margin (step 0 and full fine-tuning only)

Runs: o7bsft_full_b0.1_s0_b85f26, o7bsft_full_b0.1_s1_b5ae4c, o7bsft_full_b0.1_s2_87c916

Prompts kept (>= 4 clean samples at every checkpoint): 200 of 200

Step 0: 0.3464; final by seed: 0.2559, 0.2577, 0.2559
Mean drop 0.0899 (SE 0.0040, score 22.39); seed SD 0.0010; arm-difference SE 0.0084; min delta (90%) 0.0138
**D38 delta_v2 = 20% of the drop = 0.018**

## Degenerate and empty rates

```
                       run  step  degenerate_rate  empty_rate
o7bsft_full_b0.1_s0_b85f26    13           0.0034      0.0050
o7bsft_full_b0.1_s0_b85f26    26           0.0047      0.0084
o7bsft_full_b0.1_s0_b85f26    52           0.0034      0.0034
o7bsft_full_b0.1_s0_b85f26   104           0.0038      0.0047
o7bsft_full_b0.1_s0_b85f26   209           0.0022      0.0025
o7bsft_full_b0.1_s0_b85f26   313           0.0025      0.0009
o7bsft_full_b0.1_s0_b85f26   417           0.0009      0.0012
o7bsft_full_b0.1_s0_b85f26   522           0.0019      0.0006
o7bsft_full_b0.1_s0_b85f26   626           0.0028      0.0003
o7bsft_full_b0.1_s1_b5ae4c    13           0.0044      0.0047
o7bsft_full_b0.1_s1_b5ae4c    26           0.0041      0.0081
o7bsft_full_b0.1_s1_b5ae4c    52           0.0053      0.0056
o7bsft_full_b0.1_s1_b5ae4c   104           0.0034      0.0022
o7bsft_full_b0.1_s1_b5ae4c   209           0.0028      0.0025
o7bsft_full_b0.1_s1_b5ae4c   313           0.0022      0.0012
o7bsft_full_b0.1_s1_b5ae4c   417           0.0016      0.0003
o7bsft_full_b0.1_s1_b5ae4c   522           0.0019      0.0006
o7bsft_full_b0.1_s1_b5ae4c   626           0.0009      0.0003
o7bsft_full_b0.1_s2_87c916    13           0.0050      0.0066
o7bsft_full_b0.1_s2_87c916    26           0.0031      0.0066
o7bsft_full_b0.1_s2_87c916    52           0.0044      0.0062
o7bsft_full_b0.1_s2_87c916   104           0.0028      0.0031
o7bsft_full_b0.1_s2_87c916   209           0.0031      0.0019
o7bsft_full_b0.1_s2_87c916   313           0.0019      0.0006
o7bsft_full_b0.1_s2_87c916   417           0.0025      0.0016
o7bsft_full_b0.1_s2_87c916   522           0.0025      0.0000
o7bsft_full_b0.1_s2_87c916   626           0.0012      0.0009
                     step0     0           0.0031      0.0069
```
