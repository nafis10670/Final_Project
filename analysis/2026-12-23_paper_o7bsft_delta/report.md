# OLMo-2-7B-SFT A/A noise check for delta

Full fine-tuning seed i (arm) against the other two seeds (reference); true D = 0. cosine_distance_v1, KL axis, steps [0, 13, 26, 52, 104, 209, 313, 417, 522, 626], 50 grid points, 90% interval, 10,000 resamples, shared prompt draws.

|   arm_seed |       D |     se |      lo |     hi |   grid_max |   dropped_grid_fraction |
|-----------:|--------:|-------:|--------:|-------:|-----------:|------------------------:|
|          0 | -0.0029 | 0.002  | -0.0063 | 0.0003 |     2.6803 |                  0.023  |
|          1 |  0.001  | 0.0023 | -0.0027 | 0.0048 |     2.6803 |                  0.022  |
|          2 |  0.0019 | 0.0021 | -0.0015 | 0.0055 |     2.6803 |                  0.0231 |

D38 candidate: 20% of the full fine-tuning drop (0.0901) = 0.0180.

## Power: P(H0 supported | true D = 0)

|   delta |   share of drop |   SE 0.002 |   SE 0.003 |   SE 0.004 |   SE 0.005 |   SE 0.006 |
|--------:|----------------:|-----------:|-----------:|-----------:|-----------:|-----------:|
|  0.0135 |            0.15 |          1 |          1 |       0.92 |       0.71 |       0.46 |
|  0.018  |            0.2  |          1 |          1 |       1    |       0.95 |       0.83 |
|  0.0225 |            0.25 |          1 |          1 |       1    |       1    |       0.96 |
