# Matched-KL robustness test: cosine_distance_v2

**Robustness check. Not the primary verdict.**

Runs: configs/paper/o7bsft_main_arms.txt; standard checkpoints [13, 26, 52, 104, 209, 313, 417, 522, 626].
delta_v2 = 0.018; interval 0.9; 10000 resamples, prompts drawn shared; prompts kept (>= 4 clean everywhere): 200 of 200.

```
arm             metric      D     se     lo     hi  grid_max  n_resamples_partial                      verdict
 r1 cosine_distance_v2 0.0168 0.0027 0.0122 0.0211    2.6803                 5042                 inconclusive
 r1 cosine_distance_v1 0.0166 0.0027 0.0120 0.0209    2.6803                 5042 same prompts, for comparison
 r4 cosine_distance_v2 0.0190 0.0036 0.0131 0.0249    2.6803                 5042                 inconclusive
 r4 cosine_distance_v1 0.0189 0.0036 0.0129 0.0249    2.6803                 5042 same prompts, for comparison
r16 cosine_distance_v2 0.0202 0.0036 0.0142 0.0259    2.6803                 5042                 inconclusive
r16 cosine_distance_v1 0.0199 0.0036 0.0139 0.0258    2.6803                 5042 same prompts, for comparison
r64 cosine_distance_v2 0.0159 0.0023 0.0121 0.0196    2.6803                 5042                 inconclusive
r64 cosine_distance_v1 0.0158 0.0022 0.0121 0.0194    2.6803                 5042 same prompts, for comparison
```

## Degenerate rate and empty-response rate (mean over seeds)

```
     degenerate_rate                                 empty_rate                                
arm             full      r1     r16      r4     r64       full      r1     r16      r4     r64
step                                                                                           
0             0.0031  0.0031  0.0031  0.0031  0.0031     0.0069  0.0069  0.0069  0.0069  0.0069
13            0.0043  0.0043  0.0045  0.0042  0.0042     0.0054  0.0068  0.0058  0.0066  0.0068
26            0.0040  0.0043  0.0039  0.0051  0.0041     0.0077  0.0043  0.0055  0.0053  0.0059
52            0.0044  0.0020  0.0016  0.0028  0.0037     0.0051  0.0017  0.0017  0.0046  0.0040
104           0.0033  0.0004  0.0006  0.0009  0.0023     0.0033  0.0000  0.0000  0.0002  0.0021
209           0.0027  0.0016  0.0008  0.0013  0.0020     0.0023  0.0000  0.0000  0.0000  0.0008
313           0.0022  0.0005  0.0004  0.0011  0.0010     0.0009  0.0000  0.0000  0.0000  0.0002
417           0.0017  0.0010  0.0006  0.0013  0.0011     0.0010  0.0000  0.0000  0.0000  0.0002
522           0.0021  0.0005  0.0007  0.0005  0.0011     0.0004  0.0000  0.0000  0.0000  0.0000
626           0.0017  0.0010  0.0006  0.0017  0.0015     0.0005  0.0000  0.0000  0.0000  0.0001
```
