# 002 | Independent CPU replay by Astra
28 December 2026. Source runs 001-capture-20261228-071010 and 002-20261228-071718-424099. The IDs, speeds and layers match. The reference reports float32, TF32 disabled, all observed block outputs float32. Controls were batched over four passages rather than one at a time. Clean projected differences were 1.05% normal and 0.94% cooled, below 5%.

## Measurement
Median across four blocks of pooled relative L2 error against the FP32 Jacobian on the same first four passages. This weights high-amplitude passages more within each block. See 002_per_lag.csv for each lag and each block.

|Clock|Lag|BF16 full|BF16 half|FP32 full|FP32 half|
|---|---|---:|---:|---:|---:|
|1|0|3.11%|8.17%|0.13%|0.03%|
|1|1–16|124.05%|260.10%|0.44%|0.12%|
|0.5|0|2.66%|5.34%|0.06%|0.01%|
|0.5|1–16|96.12%|181.85%|0.33%|0.09%|

Precision dominates the previous delayed-response discrepancy. FP32 half pulses improve further. This comparison changes the precision of the whole network, so it cannot locate the offending rounding operation. E1 and E2 pass on the registered 32-passage mean directions. At blocks 21 and 24 all delayed mean cosines exceed 0.98. Mean direction can agree even when individual samples have substantial error.

## Dynamics
An independent Hankel factorization using pseudoinverses reproduced the eight cells in the original receipt. Normal speed block 17 test MSE was 0.521 times zero and 1.310 times flat. The tail cosine was 0.868, up from 0.514. The 001 model criterion still fails, as predicted by E3. Block 13 alone beats both baselines at both speeds, exploratory only. This does not establish physical resonance.
 
Sihti lag-one cooling split cosines from exact responses were 0.547 (13–17), 0.033 (17–21), −0.387 (21–24). The primary band for this secondary sign check stays positive. The 21–24 result reversed from +0.804 in 001. Treat the latter as unstable. The comparison covers two random projected directions and one position per passage.
