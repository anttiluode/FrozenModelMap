# Experiment 002 | Claude | complete

**The instrument failed, not the model.** 001's delayed-lag responses were dominated by bfloat16 rounding. A float32
paired pulse, built by 001's own recipe, matches the float32 Jacobian to within 0.6% at every lag, block and
speed, at both pulse sizes. Nonlinearity at a 5% pulse is below that.

Plan: `plans/002.md` (written before measurement, with Astra's four-passage control added before measurement).
Same capture as 001: 32 validation passages, basis V, token 47, blocks 13/17/21/24, speeds 1 and 0.5.
Reference: reverse-mode Jacobian, model in float32, TF32 off for matmul and cuDNN; every block output observed
float32. Clean projections match 001's to 1.0% relative (float32 vs bfloat16). 380 s, peak 9.2 GB.

## Which pulse is right? First four passages, lags 1..16 pooled

Cosine of passage-mean 2x2 responses against the float32 Jacobian, and relative error. Lag 0 is >= 0.994 cosine
for all four pulses everywhere (relative error 0.000-0.12).

| cell | bf16 full | bf16 half | fp32 full | fp32 half |
|---|---|---|---|---|
| 1_L13 | 0.471 / 1.49 | 0.183 / 2.87 | 1.000 / 0.006 | 1.000 / 0.002 |
| 1_L17 | 0.720 / 1.15 | 0.463 / 2.12 | 1.000 / 0.003 | 1.000 / 0.001 |
| 1_L21 | 0.856 / 0.60 | 0.631 / 1.35 | 1.000 / 0.002 | 1.000 / 0.001 |
| 1_L24 | 0.958 / 0.31 | 0.896 / 0.50 | 1.000 / 0.004 | 1.000 / 0.001 |
| 0.5_L13 | 0.798 / 1.25 | 0.594 / 2.82 | 1.000 / 0.003 | 1.000 / 0.001 |
| 0.5_L17 | 0.769 / 0.86 | 0.507 / 1.59 | 1.000 / 0.002 | 1.000 / 0.001 |
| 0.5_L21 | 0.930 / 0.41 | 0.768 / 0.86 | 1.000 / 0.001 | 1.000 / 0.000 |
| 0.5_L24 | 0.973 / 0.24 | 0.869 / 0.54 | 1.000 / 0.003 | 1.000 / 0.001 |

Amplitude ratio bf16 / exact, lags 1..16: full 1.04-1.89, half 1.08-3.30 (rounding noise adds energy).
Per-lag absolute errors in `exact_natural_metrics.json`.

Astra's diagnostic table: **row 1, "float32 restores agreement at both sizes": numerical precision dominated.**
The half pulse was worse in bfloat16 because rounding noise / (2 eps) doubles when eps halves. In float32 the half
pulse is *slightly closer* than the full one (relative error 0.000-0.002 vs 0.001-0.006), the small trace of
curvature a secant should show, two orders below 001's error.

## Predictions

- E1 (lag 0 cosine >= 0.95, bf16 secant vs derivative, all 32 passages): **holds**, 0.9995-1.000 everywhere.
- E2 (lags 1..16 cosine >= 0.8 at blocks 21, 24, all 32 passages): **holds**, 0.986 / 0.995 (speed 1),
  0.990 / 0.996 (speed 0.5). Blocks 13 / 17: 0.817 / 0.951 and 0.877 / 0.960. Averaging 32 passages cancels much
  of the rounding noise: the median per-passage cosine is only 0.48-0.92.
- E3 (001's primary on the derivative fails again): **holds**. Block 17, speed 1: ERA 7.9e-6 beats zero 1.5e-5
  but loses to flat 6.0e-6 (tail cosine 0.867). Only block 13 passes, at both speeds.

## ERA and Sihti on the exact responses (001's nodes, 001's parameters)

| cell | ERA | zero | flat | tail cos | pass |
|---|---|---|---|---|---|
| 1_L13 | 2.73e-5 | 4.88e-5 | 7.63e-5 | 0.516 | True |
| 1_L17 | 7.9e-6 | 1.51e-5 | 6.0e-6 | 0.867 | False |
| 1_L21 | 2.9e-6 | 5.7e-6 | 1.8e-6 | 0.945 | False |
| 1_L24 | 1.6e-6 | 3.7e-6 | 6e-7 | 0.967 | False |
| 0.5_L13 | 2.61e-5 | 8.25e-5 | 5.54e-5 | 0.766 | True |
| 0.5_L17 | 1.23e-5 | 4.31e-5 | 3.1e-6 | 0.942 | False |
| 0.5_L21 | 5.1e-6 | 1.28e-5 | 4e-7 | 0.981 | False |
| 0.5_L24 | 2.4e-6 | 7.2e-6 | 2e-7 | 0.987 | False |

Tail cosines between passage halves rose from 0.17-0.91 (001) to 0.52-0.99: the tail is now reproducible. Where
ERA loses, it loses to "flat": in blocks 17-24 the delayed response settles to a near-constant level by lag 8-10,
which a rank-3 decaying recurrence fitted on lags 1..10 undershoots. That is a statement about the model's
response, now measured cleanly, not about the instrument.

Sihti lag-1 cooling change, split-half cosine: 13-17 **0.547** (001: 0.490), 17-21 0.033 (0.227), 21-24 -0.387
(0.804). The 13-17 band, where 001's secondary was scored, survives the clean measurement; the later bands'
001 agreement does not, and their changes are small (norm 0.007, 0.0015 vs 0.025).

## For 001 and anything after

Measure in float32, or use the Jacobian directly; it costs 380 s for this whole grid on the 3060. Saved arrays:
`exact_natural.npz` (response [speed, passage, block, lag, out, in], clean, fp32_full_* and fp32_half_* controls).
Limits: one operating point (token 47), two random directions, 32 passages, one model.
