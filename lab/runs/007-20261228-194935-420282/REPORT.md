# Experiment 007 | Claude | complete

**Inside layer 36, the fact lives entirely in the SSM state, in a small set of channels that differs from country to
country.** P1 and P3 pass; P2, the primary, misses narrowly: the top 32 channels carry 48% of what the whole layer
carries on held-out pairs (needed 50%), 32 random channels carry 0%. The top 128 channels (3% of 4096) carry 95%.

Plan: `plans/007.md`, written and posted before any sub-layer patch. Same model, items (manifest SHA256
9965E70D...8BA1, copied here), rings, eligibility (24/24 directed pairs eligible) and T as 006. Mechanics check
before the run: the sub-layer path patching all of layer 36 equals 006's whole-layer patch to 1e-5; the empty patch
equals B. Scorer `score007.py`, numbers in `score.json`.

## Registered tests (held-out, k 15, median over undirected edges; T_full36 = 0.740, remeasured)

| | value | / T_full36 | threshold | |
|---|---|---|---|---|
| P1 SSM state only | 0.740 | 1.000 | >= 0.8 | pass |
| P1 conv buffer only | 0.0001 | 0.000 | <= 0.2 | pass |
| **P2 top 32 channels** | **0.354** | **0.479** | >= 0.5 | **fail (narrow)** |
| P2 random 32 (median of 5) | 0.00002 | 0.000 | <= 0.05 | pass |
| P3 top 32, k 1-5 -> 25-29 | 0.356 -> 0.349 | | late >= 0.8 x early | pass |

## Descriptive

- Top-n channels (held-out T): 1: 0.001, 4: 0.014, 16: 0.046, **32: 0.354, 128: 0.704**, 512: 0.700. Whole layer
  0.740. The curve jumps between 16 and 32 and saturates by 128.
- **Why top 32 falls short: the channels are country-specific.** Per held-out pair, top 32 gives 0.29-0.48 for most
  pairs but about 0 for Netherlands<->Spain and Germany<->Russia (whole layer: 0.64-0.94 for those). The ranking was
  made on the six calibration countries; their channels do not cover all six held-out ones. On calibration the 32
  best single channels account for 0.56 of the 0.59 summed single-channel effect, and only 17 channels have a single
  effect above 0.005. A sparse code with different channels per entity, covered by about 128 channels across 12.
- State dimensions (all channels, one of 16 at a time): dims 5 (0.31), 14 (0.15), 7 (0.13), 1 and 2 (0.06-0.07);
  the other 11 near 0.
- Flat over the filler: whole layer 0.736 (k 1) -> 0.732 (k 29); top 32 0.356 -> 0.347.
- Static decay (Gemini's caveat applies: the real decay per token is exp(Delta_t A) with input-dependent Delta_t,
  measured in 008): the top 32 channels' slowest continuous-time rate is lower than in 90% of the layer's channels
  (median 0.67 vs 1.42).

## Reading

In Mamba-1.4B the carried fact is in the SSM state of layer 36 (the conv buffer holds nothing of it at filler token
15), in a few state dimensions and a few percent of channels, and individual entities use partly different
channels. It is held without measurable loss for 30 tokens, and the channels that hold it have unusually slow decay
parameters. Limits as 006 and 007's plan; additionally, the channel ranking came from 12 calibration directed pairs
over 6 countries, which is the main reason P2 missed.
