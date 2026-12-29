# Experiment 004 | Claude | complete

**The primary test fails.** At block 17, a two-hop cue (country described, not named) does not leave a
higher-dimensional local cut over the filler than the explicit control: E 5+/7-, D 6+/6- (C1, both needed p < .05).
C2 (localisation) fails at every block and at block 17 runs strongly the other way. C3 (use vs no-use) leans as
predicted at blocks 13 and 17 (9+/3-, p = .073) but does not pass. The pre-divergence equality check is clean:
0 violations at every block.

Plan: `plans/004.md` with Astra's binding freeze addendum. Items: frozen manifest SHA256 9965E70D...8BA1, copied into
this folder. One uninterrupted run, 08:44 to ~10:40, 72 sequences, float32, k = 16 orthonormal output probes, full
2048-d input side, window 8. Scorer: `score004.py` (written after the run, implements the plan and addendum; no
choices made after looking at outcomes other than a fix for unequal sequence lengths in the descriptive curve average).
Full numbers and per-entity values: `score.json`.

## Registered tests (12 entities, one-sided exact sign test, no ties)

| block | C1 E | C1 D | C1 pass | C2 E | C2 D | C3 S (use - no-use) |
|---|---|---|---|---|---|---|
| 13 | 5/7, p .81 | 5/7, p .81 | no | 4/8 | 4/8 | 9/3, p .073 |
| **17 (primary)** | **5/7, p .81** | **6/6, p .61** | **no** | 2/10 | 1/11 | 9/3, p .073 |
| 21 | 10/2, p .019 | 10/2, p .019 | yes | 7/5 | 2/10 | 5/7 |
| 24 | 9/3, p .073 | 9/3, p .073 | no | 9/3 | 10/2, p .019 | 6/6 |

Only block 17 C1 is primary. Block 21 C1 passes, but as one of three non-primary blocks it carries no claim.

## Descriptive

- C2 at block 17 is reversed in 11 of 12 entities for D (one-sided p for the registered direction .9998): near the
  cue end, the described country gives a *lower*-dimensional local cut than the named one, relative to the moved
  placement. The two cue phrasings differ in wording right at the cut ("famous for the Eiffel Tower" vs "goes by the
  name of France"), so this is most simply a wording effect at the cue, not a liveness effect.
- Direct cue -> answer sensitivity (S, last 4 cue tokens to the two answer positions) is larger for the named
  country than the described one at every block, in both placements (block 17: early 3.70 vs 3.07, late 9.42 vs
  4.05). The answer reads the named entity more directly. This is the retrieval-type signature the plan described,
  and it goes with explicit naming, not with the two-hop condition.
- R and S at C1 lean two-hop > explicit at blocks 13/17 (R 8/4 at both) but were not registered.

## Reading

A held, unspoken intermediate does not show up as extra dimensionality in the local 8 x 8 token cut across the
filler, at the block we bet on. If the model keeps the country, it is not visible this way at block 17; the
cue -> answer slices suggest the answer reaches back to the cue tokens directly (retrieval) rather than through a
relayed local state (maintenance), and does so more for the named entity. The items allow shortcut associations
(Eiffel Tower -> Paris without France), which the addendum stated in advance; this result does not distinguish
"no hidden country" from "hidden country not relayed through local cuts".

Not done here (deferred by the addendum): time invariance, the unembedding readout variant.

## Added afterwards (28 Dec, evening): did Qwen answer the items?

Not checked before 004; found by 006's gate 0 (`items/gate006.py`, `items/006_gate0.json`). 12-way forced choice
over the 12 capitals (summed log-prob of " <capital>" after "? It is"; greedy generation hedges and is useless):

| Qwen3-1.7B | two-hop early | explicit early | two-hop late | explicit late |
|---|---|---|---|---|
| right capital ranked first | 5/12 | 9/12 | 8/12 | 10/12 |

Most misses pick "Paris". So in most two-hop items Qwen did not resolve the country at all, and C1's failure cannot
separate "the country is not carried through local cuts" from "no country was formed". The descriptive finding
(stronger direct cue -> answer sensitivity for the named country) is also partly this: the named items are the
ones Qwen solves. A rerun would need items Qwen answers (Mamba-1.4B answers these at 11-12/12).
