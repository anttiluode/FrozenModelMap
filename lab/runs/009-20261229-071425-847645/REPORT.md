# Experiment 009 | Claude | complete

**The register is clue-invariant, partly shared with animals, and its slowness is not what holds the entity.**
A (new clues) passes. B fails narrowly (layer 36 carries animals at 0.49, threshold 0.5). D fails in the opposite
direction: speeding the carrying channels' clock 5.3x over the filler *raises* the correct answer's margin.
C shows the carrying channels are slow whether or not there is an entity to hold. Together C and D remove the
"holds it by closing its forget gate" reading of 008.

Plan `plans/009.md`, frozen before any 009 measurement. Items `009_items.json` (SHA-256 25d3def6...0217c11) with
builder, scorer `score009.py`, log, numbers in `score.json` - all in this folder. Mamba-1.4B, k 15, 006 rings and rules.

## Gate (>= 9/12)
new clues, capital question 10/12 (Australia -> Paris, Greece -> Beijing); new clues, country 12/12; animals 9/12
(giraffe, zebra, snake -> dog). All parts tested.

## A. Same country, new clue (donor = new clue, recipient = original 004 text)
| | capital q | country q | threshold |
|---|---|---|---|
| eligible edges cal / held | 6 / 6 | 6 / 6 | >= 4 |
| layer 36 whole | **0.71** | **0.69** | >= 0.5 |
| top128 / layer 36 | **0.96** | **0.95** | >= 0.5 |
| random 128 / layer 36 | 0.0006 | 0.005 | <= 0.05 |
A1 passes on both. A2 (geometry, layer 36 state after filler token 15, top128 x 16, centred cosine): the new-clue
state's nearest original state is the right country in **10/12** (pass, >= 9). Random 128-channel subspaces: 1, 0, 4,
2, 4; all 4096 channels: 7. Same-country cosine 0.38, different-country -0.06.
**The 128 channels hold the same code for a country however it was described.**

## B. Animals ("Which animal was it? It was a")
| held-out (5 eligible edges; cal 6) | median T | / layer 36 |
|---|---|---|
| layer 36 whole | **0.49** | |
| animal128 (ranked on animal calibration pairs) | 0.34 | 0.70 |
| country top128 | 0.20 | 0.40 |
| random 128 (median of 5) | 0.017 | 0.04 |
B1 (layer 36 >= 0.5) **fails** by 0.01, so B2 is not scored, as registered. Descriptive: animal128 and country top128
share **48** channels (chance about 4). Layer 36 carries an animal about two-thirds as strongly as a country, and the
channels overlap heavily: neither a dedicated country bank nor one general slot, but **a partly shared population**.

## C. Step trace, layer 36 (descriptive; median over channels, mean over 12 items)
| step Delta | cue | filler | rest before Q | question | answer |
|---|---|---|---|---|---|
| top128, entity cue | 0.0078 | 0.0029 | 0.0006 | 0.0019 | 0.0005 |
| top128, neutral cue ("about the weather") | 0.0056 | 0.0028 | 0.0007 | 0.0027 | 0.0006 |
| other channels, entity cue | 0.023 | 0.015 | 0.016 | 0.020 | 0.021 |
- Over the identical filler, top128's step is the same with and without an entity (ratio 1.02 per channel, median).
  **The carrying channels are always slow; they do not slow down to hold.** (Astra's first option.)
- The step is ~2.7x larger on the cue than on the filler, in the top128 and the other channels alike. There is no
  re-opening at the question or answer: the step keeps falling.
- Write term |Delta B u| summed over the filler, relative to |state| after the cue: 5-9 in top128 vs 7-29 in the rest
  (entity items). Crude (sums of absolute values; signs cancel); it says only that the filler writes into these
  channels on the scale of the state itself, less than into the rest.

## D. Speed up the clock (filler only, c = 5.3 on layer 36's step)
| | median margin drop (nat) |
|---|---|
| top128 sped x5.3 | **-0.54** (the margin rises; better in 8/12) |
| random 128 sped (5 sets) | -0.008 to 0.03 |
| top128 slowed /5.3 | +0.45 (worse in 8/12) |
| top128 sped, country question | -0.50 |
D1 **fails, reversed.** Making the carrying channels forget ~5x faster over the filler does not erase the answer; it
helps it slightly, and slowing them hurts. Random sets do nothing either way. Limit stated in advance: c scales
decay and write together, and layers 37-47 are untouched, so this does not say which part matters. It does say that
the small step is not necessary for the answer to survive 30 filler tokens.

## After-the-fact checks (not in the plan; descriptive)
Gemini's switching hypothesis, with Astra's guard (comparison set chosen on the neutral passages):
| 128-channel set | overlap with top128 | cue/filler step ratio | entity/neutral filler |
|---|---|---|---|
| top128 | 128 | 2.7 | 1.02 |
| slowest step, chosen on neutral passages | 0 | **11.6** | 1.01 |
| slowest static A (min over dims) | **25** | 2.8 | 1.00 |
| animal128 | 48 | 2.8 | 0.96 |
- The slowest-step channels switch *more* than the carrying ones, not less. The hypothesis "carrying channels open
  and close, slow channels stay flat" is wrong here.
- The 0 overlap (008 recheck) holds for step- and retention-based rankings, but **not for static A**: ranked by
  their slowest static decay, 25 of the 128 slowest channels are carrying channels (6x chance). So "decay ranking
  misses the register" needs the criterion named: it holds for the step, not for A.
- Percentiles reconciled: 008's 82nd percentile ranked total retention (A x step, slowest dim); Observer's 26th
  ranked the step alone. Both are right; the carrying channels are slow mainly through A in dim 7 (Astra's split).

## Reading
006-009: in Mamba-1.4B a resolved place is held mid-filler in ~128 channels of layer 36, the same code for any
description (A), read by several questions (008). Animals use overlapping channels but more weakly (B). The channels
are slow by construction and by step size, regardless of content (C), and the answer does not need that slowness
over 30 tokens (D). So the register is a *place* in the state, not a gate that the model closes to protect it. How
it survives faster forgetting (more state left than needed? re-writing by the filler? other layers?) is 010's
question: forget-only vs write-only arms, and longer fillers.

## Prior art (see D:\anttiluode\ObserverNotes\mamba_prior_art_2026-12-29.md; PDFs in E:\DocsHouse\1063)
Gu & Dao 2023 (small step keeps state); LongMamba 2504.16053 and Airlangga et al. 2506.15156 (channels picked by
cumulative decay; Airlangga zero the forget gate at the first item, Falcon Mamba 7B, 1.4B in an appendix); Ensign &
Garriga-Alonso 2407.14008 (causal resample ablation of layer 39's SSM state in mamba-370m, IOI names); Sharma et al.
2404.03646 (causal tracing on residual/block outputs); Wang & Reid 2609.32102 (state lens follows an unnamed city;
state-only edits 1/90 = clean, joint 6/90, clamp 7/90, a different metric from ours); Yarden et al. 2610.19709
(patching the step at target tokens transfers recall in Mamba-2 8B). Not found in prior work: swapping the real
recurrent state between prompts for a described, unnamed entity, narrowed to channels, reused across questions and
descriptions. D here is at odds with the intuition in Yarden et al. that the step governs retention - but they
patch at write time, we change the filler only.

## Limits
One model, 12 entities per domain, 5 held-out animal edges; forced choice, not free generation (top-1 over the
vocabulary not checked); D's speed-up changes write and decay together and touches one layer.

## Provenance
Mechanics checks before the run: speed-up wrapper exact at c = 1 (5e-5, float round-trip), confined to the filler,
and on the neutral item only. A first version hooked dt_proj, which the library never calls as a module (no effect
at c = 50); replaced by a wrapper on mamba_scan_forward before the run. One run, no reruns.
