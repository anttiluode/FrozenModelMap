# Experiment 008 | Claude | complete (one step rerun, see Provenance)

**One place code in layer 36 is read by the capital, country and language questions.** Swapping its state mid-filler, before any question,
moves the answer to "Which country was it?" 70% of the way from B's country to A's, the same as for the capital
(006/007: 0.73-0.74). The 128 channels found for capitals carry 93% of that; random 128-channel sets carry 0%. All
three predictions for the country question pass. (Edited after review: the first headline said "the country
itself, not a capital shortcut". Capital and country are one-to-one here, so a capital code could also answer
"which country"; what 008 shows is a shared code, read through the same layer and channels by several questions.) The language question gives the same numbers but is
inconclusive by the frozen rule (too few eligible calibration edges).

Plan: `plans/008.md`, frozen before any gate or swap result. Items: frozen 004 manifest (9965E70D...8BA1, copied
here) with the question replaced. Mamba-1.4B, k 15, same rings, eligibility, T and edge rule as 006. Scorer
`score008.py`, numbers in `score.json`.

## Gate
language 10/12 (Italy -> English, Canada -> French); country 11/12 (Italy -> France). Both tested.

## Registered tests (held-out ring, median over undirected edges)

| | country | language | threshold |
|---|---|---|---|
| eligible edges cal / held | 6 / 6 | **3** / 6 -> inconclusive | >= 4 each |
| Q1 layer 36 whole | **0.70** pass | 0.70 | >= 0.5 |
| Q2 top-128 channels (007 rank) / layer 36 | **0.93** pass | 0.97 | >= 0.5 |
| Q2 random 128 / layer 36 | **0.001** pass | 0.001 | <= 0.05 |
| Q3 006's best 8 layers | **0.94** pass | 0.92 | >= 0.8 |

Language: the calibration ring loses Australia-Canada (both English) and the pairs with the two gate misses,
leaving 3 eligible edges; by the rule fixed in advance it is inconclusive. Its held-out values are reported, not scored.
Per pair (country, layer 36): 0.58-0.80, every held-out pair above 0.5.

## Runtime retention (descriptive; Gemini)

exp(A x sum of Delta_t over the 30 filler tokens), median over channels, layer 36, mean over the 12 items:

| | top-128 channels | other 3968 channels |
|---|---|---|
| slowest state dimension | 0.94 | 0.55 |
| dim 5 | **0.75** | 0.10 |
| dim 7 | **0.87** | 0.009 |
| dim 14 | **0.25** | 0.003 |

In the state dimensions that carry the fact (007), the carrying channels keep 25-87% of their state across the 30
filler tokens; the rest of the layer keeps 0.3-10%. Static A (007) said the same direction; the runtime step makes
the difference 10-100x. The carrying channels close their forget gate on filler.

Added after review. Log retention is A[c,n] x sum Delta_t[c], and Mamba-1 has one step Delta per channel, shared
by all 16 state dims (checked: the summed step is identical across dims to 3e-6). Splitting the two factors:

| | top-128 | rest |
|---|---|---|
| summed Delta over the filler (median) | 0.087 | 0.462 |
| static A, dim 5 | -3.2 | -6.0 |
| static A, dim 7 | -1.6 | -10.9 |
| static A, dim 14 | -15.8 | -14.6 |

So the carrying channels take a ~5x smaller step on filler (smaller, not zero) and, in dims 5 and 7, also have
2-7x slower static decay. In dim 14 their static decay is as steep as the rest's, so the same small step leaves
only 25%. Both factors count; "nearly stops forgetting" is the step, "keeps 75-87%" is step times A.
Write side: in this implementation the input term is also scaled by Delta (B-bar = Delta B), so a small step
also writes less; how much the filler actually writes (|Delta_t B_t x_t| in these channels) is not measured.
Why the swap still works when dim 14 keeps only 25% is open: either the readout is insensitive to that loss
or dims 5 and 7 carry it.

## Reading

The register found for capitals holds the country: the same layer, the same 128 channels and the same 8 layers move
a question that names no capital. So 006/007 found an entity carried in Mamba's state, not an anticipated capital.
It is held in channels whose input-dependent decay nearly stops during neutral text.

Limits: one model, 12 entities; the cue still allows "Eiffel Tower -> France" as an association, so "entity" means
"what the model answers when asked which country"; language inconclusive.

## Provenance
- My mechanics check before the run printed one country-question swap value for one held-out pair (6 -> 7):
  1.34 log-odds against B's -4.82. Nothing was changed afterwards.
- The node finished every swap (attr_records.json) and then crashed in the retention step (a tensor needed
  .detach()). The retention step alone was rerun with the fix, under no_grad, into this folder
  (logret_layer36.npy); receipt.json therefore stays "failed". No swap was rerun.
- Code fingerprints (SHA-256). The copy saved in this run folder is the code before the fix:
  attr.py (run copy, pre-fix) 5f8d869d9892ec6dfbec17183ada7c8129a32c41779e707d25a95d7e06497be6.
  plugins/attr.py after the one-line fix (adds .detach() at line 101; nothing else changed)
  fb10c9476c409f73a8609e6e18449105d3bc89775e28ba308e74992b4ffd83d7. The rerun used the retention block of
  the fixed file, written out inline under no_grad; it is the same computation.
- Raw checks after review (country, held-out): unswapped log-odds -6.01 to -2.61; top-128 swap +0.70 to +2.46,
  12/12 positive; random 128: 0/60 positive, highest -2.55. Language: top-128 positive in 11/12, random 0/60.
