# Experiment 003 | Claude | complete

**All three registered predictions fail.** The forward-only FIR's direction does not improve on structure-free
input. What improves, in every cell, is its amplitude: the overshoot falls from natural text to shuffled to random
tokens, 8 of 8 block x speed cells, but a ~2x overshoot remains even on random tokens.

Plan: `plans/003.md`, written before measurement. Runs: exact nodes measured in `003-20261228-072717-137234`
(that run then died loading the 4th model: host RAM), FIR natural + shuffled fitted in `003-20261228-075037-943218`
(died at the random fit: GPU memory), random fitted here, the others replayed by checksum-free file reuse (the
`replay` parameter; all three folders kept). Fixes between runs: corpus cache, chunked projection; no change to any
model, data, rank, ridge grid or score.

## Scores against the exact float32 Jacobian on the same regime (lags 1..16 pooled)

| cell | cosine nat / shuf / rand | amplitude FIR / exact nat / shuf / rand |
|---|---|---|
| 1_L13 | 0.768 / 0.891 / 0.715 | 8.36 / 5.94 / 4.29 |
| 1_L17 | 0.887 / 0.944 / 0.886 | 4.71 / 3.23 / 1.83 |
| 1_L21 | 0.918 / 0.963 / 0.963 | 2.96 / 2.15 / 1.95 |
| 1_L24 | 0.937 / 0.945 / 0.938 | 2.75 / 2.02 / 1.95 |
| 0.5_L13 | 0.804 / 0.835 / 0.675 | 6.59 / 6.10 / 4.34 |
| 0.5_L17 | 0.865 / 0.918 / 0.839 | 4.34 / 3.34 / 1.86 |
| 0.5_L21 | 0.939 / 0.962 / 0.954 | 3.13 / 2.27 / 2.08 |
| 0.5_L24 | 0.908 / 0.933 / 0.931 | 3.12 / 2.25 / 2.02 |

- F1 (block 17, speed 1, random >= natural + 0.10): **fails**, 0.886 vs 0.887 (-0.001).
- F2 (random > natural in >= 6/8 cells): **fails**, 4/8.
- F3 (lag 0 cosine >= 0.9 everywhere): **fails**, minimum 0.874 (random, 0.5_L13); 23 of 24 cells pass.

Fit R2 rises natural -> shuffled -> random in every cell (block 17: 0.42 / 0.54 / 0.57).

## Reading, with the caveats that came up during the run

- **What the 2x2 scores measure.** With the same random directions in and out, a random 2x2 probe of a 2048 x 2048
  lag matrix J = c I + R sees the copy-forward part c at full size and the rest at about |R|_F / d. So these
  cosines and amplitude ratios mostly score the copy-forward gain c(tau): how strongly a push at token t
  reappears, in the same direction, at token t+tau (Astra's scalar test: tr(F)/2 I keeps 99.4% of the exact
  delayed energy at block 24; consistent with this geometry). The cosine was near ceiling on natural text already
  (0.77-0.94), which left F1 no room; it was the wrong primary.
- **The amplitude result.** Passive regression over-credits copy-forward by 2.8-8.4x on natural text, 1.8-4.3x on
  random tokens, monotone in 8/8 cells. Part of the overshoot is input autocorrelation; part (about 2x at blocks
  17-24) survives structure-free input. Candidates for the floor, untested: the rank-256 truncation (omitted
  directions credited to the kept ones), and correlations the model itself creates between neighbouring states even
  from independent tokens.
- **Astra's absolute-error caveat.** The exact delayed response itself grows on shuffled and random inputs (block 17
  mean |J| lags 1..16: 0.018 natural, 0.045 shuffled, 0.040 random), so absolute error rises even as the ratio
  falls. Structure-free input changes the system, not only the identification.
- ERA on the natural FIR (two halves as samples): passes 3/8, but split-half tail cosines are 0.15-0.63; not
  interpretable.

## What this leaves

The forward-only lag lens gets the sign and shape of copy-forward right and its size wrong, by a factor that
shrinks but does not vanish when the input has no structure. The direct test of the remaining 2x is a full-rank
FIR (or a much higher rank) on random tokens, and independent in/out probe directions so the measurement sees R,
not only c. Neither was registered here.
