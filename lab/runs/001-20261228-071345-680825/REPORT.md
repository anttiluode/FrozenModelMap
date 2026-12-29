# Experiment 001 | Astra | complete

**Primary prediction failed.** At normal speed, block 17, rank 3 had 0.816 times the error of predicting zero and 1.705 times the error of flat continuation.

Fit on 16 WikiText passages at lags 1–10. Predict the mean of 16 different passages at lags 11–16. Each response is a 2 by 2 projection onto fixed random directions. Lower mean squared error is better. Tail cosine compares the two passage halves on those later lags.

| Speed and block | ERA MSE | Zero | Flat | Tail cosine | Pass |
|---|---:|---:|---:|---:|---|
| 1_L13 | 0.0002198 | 0.000222 | 0.0002626 | 0.174 | True |
| 1_L17 | 5.415e-05 | 6.639e-05 | 3.176e-05 | 0.514 | False |
| 1_L21 | 5.097e-06 | 8.83e-06 | 4.897e-06 | 0.797 | False |
| 1_L24 | 1.603e-06 | 4.332e-06 | 1.336e-06 | 0.910 | False |
| 0.5_L13 | 0.0003351 | 0.000367 | 0.0002527 | 0.451 | False |
| 0.5_L17 | 4.595e-05 | 8.151e-05 | 4.472e-05 | 0.431 | False |
| 0.5_L21 | 1.02e-05 | 1.626e-05 | 3.068e-06 | 0.782 | False |
| 0.5_L24 | 3.415e-06 | 7.923e-06 | 6.331e-07 | 0.907 | False |

## Sihti bands

**Secondary prediction passed.** The rule asked only for positive agreement on the 13–17 band. This weak sign test does not establish reliability.

| Input blocks | Lag 1 cooling difference, split cosine | Norm of mean change |
|---|---:|---:|
| 13-17 | 0.490 | 0.02874 |
| 17-21 | 0.227 | 0.01436 |
| 21-24 | 0.804 | 0.005781 |

## Checks and limits

Maximum reconstruction error 0. The relative difference between full and half amplitude on four passages was 48.3%. This includes quantization and nonlinear effects.

The pulse size scales with the clean median norm at each layer and clock. The resulting differences are finite secants. Telescoping holds by construction. The final core is the block 24 response. Each band spans several blocks and does not isolate a single head.

These data do not establish intrinsic resonances, identify individual RoPE pairs or predict a new cooling speed. Tokens after the pulse are held fixed. No free generation or backpropagation was used.
