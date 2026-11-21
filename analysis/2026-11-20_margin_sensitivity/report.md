# Margin sensitivity of the matched-KL verdicts (Qwen2.5-0.5B-Instruct)

Metric cosine_distance_v1, KL axis, 90% intervals from the committed matched-KL analyses (no new bootstrap). Full fine-tuning drop = 0.0767; pre-registered delta = 0.015 (19.6% of the drop). min_margin is the smallest margin at which the interval lies inside [-m, +m]. Only the pre-registered delta gives the primary verdict; the other columns are a sensitivity analysis.

| comparison | arm | reference | D [90% interval] | min margin | min margin, % of drop | 5% (0.0038) | 10% (0.0077) | 15% (0.0115) | 20% (0.0153) | 25% (0.0192) | delta 0.015 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | r1 | full | +0.0039 [+0.0011, +0.0066] | 0.0066 | 8.7% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| main | r4 | full | +0.0058 [+0.0009, +0.0109] | 0.0109 | 14.2% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| main | r16 | full | +0.0040 [+0.0004, +0.0074] | 0.0074 | 9.6% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| main | r64 | full | +0.0067 [+0.0034, +0.0098] | 0.0098 | 12.8% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| a2 | r16attn | full | +0.0066 [+0.0037, +0.0092] | 0.0092 | 12.0% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| a2 | r16mlp | full | +0.0050 [+0.0018, +0.0082] | 0.0082 | 10.7% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| a2_vs_r16 | r16attn | r16 | +0.0032 [+0.0004, +0.0062] | 0.0062 | 8.0% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a2_vs_r16 | r16mlp | r16 | -0.0000 [-0.0035, +0.0036] | 0.0036 | 4.7% | equivalent | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.05 | r64_b0.05 | full_b0.05 | -0.0021 [-0.0075, +0.0036] | 0.0075 | 9.8% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0005 [-0.0055, +0.0063] | 0.0063 | 8.2% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0013 [-0.0058, +0.0031] | 0.0058 | 7.5% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.5 | r4_b0.5 | full_b0.5 | +0.0016 [-0.0028, +0.0057] | 0.0057 | 7.4% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_frontier | full_b0.05 | full_b0.1 | +0.0092 [+0.0052, +0.0130] | 0.0130 | 17.0% | different | inconclusive | inconclusive | equivalent | equivalent | equivalent |
| a1_frontier | full_b0.5 | full_b0.1 | -0.0029 [-0.0077, +0.0021] | 0.0077 | 10.1% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |

Number of comparisons that stay equivalent at each margin:

- 5% of the drop (0.0038): 1 of 14
- 10% of the drop (0.0077): 8 of 14
- 15% of the drop (0.0115): 13 of 14
- 20% of the drop (0.0153): 14 of 14
- 25% of the drop (0.0192): 14 of 14
