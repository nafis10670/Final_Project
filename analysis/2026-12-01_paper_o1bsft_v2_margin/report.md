# cosine_distance_v2 margin (step 0 and full fine-tuning only)

Prompts kept (>= 4 clean samples at every checkpoint): 199 of 200

Step 0: 0.3967; final by seed: 0.3001, 0.2943, 0.3032
Mean drop 0.0975 (SE 0.0046, score 21.02); seed SD 0.0045; arm-difference SE 0.0088; min delta (90%) 0.0145
**D38 delta_v2 = 20% of the drop = 0.0195**

## Degenerate and empty rates

| run                        |   step |   degenerate_rate |   empty_rate |
|:---------------------------|-------:|------------------:|-------------:|
| o1bsft_full_b0.1_s0_9a60ea |     13 |            0.0684 |       0.0028 |
| o1bsft_full_b0.1_s0_9a60ea |     26 |            0.0647 |       0.0025 |
| o1bsft_full_b0.1_s0_9a60ea |     52 |            0.0641 |       0.0019 |
| o1bsft_full_b0.1_s0_9a60ea |    104 |            0.0641 |       0.0016 |
| o1bsft_full_b0.1_s0_9a60ea |    209 |            0.0625 |       0.0003 |
| o1bsft_full_b0.1_s0_9a60ea |    313 |            0.0531 |       0.0003 |
| o1bsft_full_b0.1_s0_9a60ea |    417 |            0.05   |       0      |
| o1bsft_full_b0.1_s0_9a60ea |    522 |            0.0444 |       0      |
| o1bsft_full_b0.1_s0_9a60ea |    626 |            0.0466 |       0      |
| o1bsft_full_b0.1_s1_b5cc9c |     13 |            0.0706 |       0.0019 |
| o1bsft_full_b0.1_s1_b5cc9c |     26 |            0.06   |       0.0025 |
| o1bsft_full_b0.1_s1_b5cc9c |     52 |            0.0663 |       0.0034 |
| o1bsft_full_b0.1_s1_b5cc9c |    104 |            0.07   |       0.0006 |
| o1bsft_full_b0.1_s1_b5cc9c |    209 |            0.0553 |       0      |
| o1bsft_full_b0.1_s1_b5cc9c |    313 |            0.0516 |       0      |
| o1bsft_full_b0.1_s1_b5cc9c |    417 |            0.0419 |       0.0003 |
| o1bsft_full_b0.1_s1_b5cc9c |    522 |            0.0466 |       0      |
| o1bsft_full_b0.1_s1_b5cc9c |    626 |            0.0469 |       0      |
| o1bsft_full_b0.1_s2_9ce8b6 |     13 |            0.0687 |       0.0019 |
| o1bsft_full_b0.1_s2_9ce8b6 |     26 |            0.0697 |       0.0016 |
| o1bsft_full_b0.1_s2_9ce8b6 |     52 |            0.0728 |       0.0028 |
| o1bsft_full_b0.1_s2_9ce8b6 |    104 |            0.0663 |       0.0012 |
| o1bsft_full_b0.1_s2_9ce8b6 |    209 |            0.0569 |       0      |
| o1bsft_full_b0.1_s2_9ce8b6 |    313 |            0.0509 |       0      |
| o1bsft_full_b0.1_s2_9ce8b6 |    417 |            0.045  |       0      |
| o1bsft_full_b0.1_s2_9ce8b6 |    522 |            0.0397 |       0      |
| o1bsft_full_b0.1_s2_9ce8b6 |    626 |            0.0463 |       0      |
| o1bsft_ref_0f3782          |      0 |            0.0634 |       0.0019 |
