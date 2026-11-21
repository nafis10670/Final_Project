# Margin sensitivity of the matched-KL verdicts (Qwen2.5-1.5B-Instruct)

Metric cosine_distance_v1, KL axis, 90% intervals from the committed matched-KL analyses (no new bootstrap). Full fine-tuning drop = 0.0836; pre-registered delta = 0.0167 (20.0% of the drop). min_margin is the smallest margin at which the interval lies inside [-m, +m]. Only the pre-registered delta gives the primary verdict; the other columns are a sensitivity analysis.

| comparison | arm | reference | D [90% interval] | min margin | min margin, % of drop | 5% (0.0042) | 10% (0.0084) | 15% (0.0125) | 20% (0.0167) | 25% (0.0209) | delta 0.0167 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | r1 | full | +0.0020 [-0.0010, +0.0050] | 0.0050 | 6.0% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| main | r4 | full | -0.0034 [-0.0062, -0.0008] | 0.0062 | 7.4% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| main | r16 | full | -0.0051 [-0.0089, -0.0014] | 0.0089 | 10.6% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| main | r64 | full | -0.0062 [-0.0096, -0.0028] | 0.0096 | 11.5% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| a2 | r16attn | full | -0.0007 [-0.0036, +0.0021] | 0.0036 | 4.3% | equivalent | equivalent | equivalent | equivalent | equivalent | equivalent |
| a2 | r16mlp | full | -0.0079 [-0.0119, -0.0039] | 0.0119 | 14.2% | inconclusive | inconclusive | equivalent | equivalent | equivalent | equivalent |
| a2_vs_r16 | r16attn | r16 | +0.0028 [-0.0007, +0.0063] | 0.0063 | 7.5% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a2_vs_r16 | r16mlp | r16 | -0.0023 [-0.0059, +0.0014] | 0.0059 | 7.1% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.05 | r4_b0.05 | full_b0.05 | +0.0110 [+0.0055, +0.0160] | 0.0160 | 19.2% | different | inconclusive | inconclusive | equivalent | equivalent | equivalent |
| a1_b0.05 | r64_b0.05 | full_b0.05 | +0.0004 [-0.0039, +0.0045] | 0.0045 | 5.4% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.5 | r4_b0.5 | full_b0.5 | -0.0026 [-0.0061, +0.0008] | 0.0061 | 7.2% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_b0.5 | r64_b0.5 | full_b0.5 | -0.0008 [-0.0045, +0.0029] | 0.0045 | 5.3% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_frontier | full_b0.05 | full_b0.1 | +0.0009 [-0.0035, +0.0063] | 0.0063 | 7.5% | inconclusive | equivalent | equivalent | equivalent | equivalent | equivalent |
| a1_frontier | full_b0.5 | full_b0.1 | -0.0110 [-0.0151, -0.0068] | 0.0151 | 18.1% | different | inconclusive | inconclusive | equivalent | equivalent | equivalent |

Number of comparisons that stay equivalent at each margin:

- 5% of the drop (0.0042): 1 of 14
- 10% of the drop (0.0084): 9 of 14
- 15% of the drop (0.0125): 12 of 14
- 20% of the drop (0.0167): 14 of 14
- 25% of the drop (0.0209): 14 of 14
