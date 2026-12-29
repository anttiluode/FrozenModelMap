# Experiment 006 | Claude | complete

**In Mamba-1.4B, the answer-relevant fact rides in the recurrent state of essentially one layer, and it does not
fade across the 30-token filler.** All registered tests pass. Swapping the state of 8 layers (picked on calibration
pairs) moves the held-out answer 99% of the way from B's capital to A's; 8 random layers move it 1%. Layer 36 alone
moves it about 73%, layer 32 a further 17%. The profile is the same for the described and the named country.

Plan: `plans/006.md` with its frozen amendments (Astra, binding; Observer Claude). Items: the frozen 004 manifest,
SHA256 9965E70D...8BA1, copied here. state-spaces/mamba-1.4b-hf, float32, TF32 off, reference PyTorch scan, state
continued token by token (the library's multi-token continuation from a cache is wrong; token by token is exact to
1.5e-6). Scorer: `score006.py` (edge rule stated in its header before scoring). Numbers: `score.json`.
Mechanics checks before the run: empty patch reproduces B exactly, all-layer patch reproduces A exactly; endpoint
drift across k at most 3e-5; tokens after the patch point identical for every pair (asserted).

Eligibility: 24/24 directed pairs in both variants (answer gaps 6-15 nats), 6 undirected edges per half.

## Registered tests (held-out ring, entities 6-11; median over undirected edges)

| | two-hop early | explicit early | threshold |
|---|---|---|---|
| M1 best8 at k 15 | **0.99** | 0.98 | >= 0.5 |
| M1 random 8 (median of 5 set medians) | **0.009** | 0.007 | <= 0.15 |
| M2 best8 mean early (k 1, 5) -> late (k 25, 29) | **0.99 -> 0.98** | 0.98 -> 0.97 | late >= 0.5 x early |
| M3 single-layer profile r, two-hop vs explicit (48 layers) | **0.998** | | >= 0.7 |

best8 (two-hop) = layers 10, 11, 28, 31, 32, 36, 37, 38. All pass.

## Descriptive

- Single layers (held-out mean T at k 15, two-hop): **36: 0.73, 32: 0.17**, then 37, 31, 10 at about 0.02 each.
  The singles sum to 0.97, so at this scale the layers act nearly additively. Same at k 1 and k 29.
- Over the filler T is flat to the second decimal (best8 0.99 at k 1, 0.97 at k 29). Re-choosing the best 8 at each k
  (M2') changes at most two low-weight members (10, 28, 33 -> 40, 44 late); layers 32, 36, 37, 38 stay in every set.
  No migration in depth and no decay over 30 tokens.
- Contiguous block of 8 around the median of best8 (27-34): 0.22, about what layer 32 alone gives. Random set 2,
  which happens to contain 31 and 32, gives 0.22 too. "A few layers", not "a depth band".
- Positive control: explicit early, best8, k 1: 0.98. The patch point works.

## Reading

The prediction that an SSM must carry the fact somewhere was guaranteed; what was not guaranteed is where. It is
carried in very few places: one layer's 4096 x 16 state accounts for three quarters of the answer, two layers for 90%,
held flat with no measurable decay across the filler, and the described country ends up in the same layers as the
named one. This is the carried shelf 004 looked for and could not find in Qwen, but the two experiments are not
comparable (different instrument, and Qwen did not resolve most two-hop items), so no architecture claim.

Limits: one model; 12 entities, 6 held-out edges; "fact" means answer-relevant information, possibly the capital or
a cue association rather than a country (shortcuts are possible); T measures transfer of log-odds between two
capitals only; 30-token filler; per-layer patches swap the whole layer state (SSM + conv), not a subspace.

Next (not registered): which part of layer 36's state (channels, state dims) carries it; how long it lasts
(longer fillers); whether it is released after use (the forgetting arm); and the Qwen counterpart on items Qwen solves.

## Prior art (added 28 Dec, evening; Gemini pointed to it, checked by reading the paper's text)

Sharma, Atkinson and Bau, "Locating and Editing Factual Associations in Mamba" (COLM 2024, arXiv 2404.03646):
causal tracing in Mamba-2.8b on short factual prompts ("Michael Jordan professionally played"). They patch the
residual hidden states and block outputs (o, s, g), not the recurrent SSM state, at the same token positions. They find
an early-middle site at the last subject token and a late site at the last prompt token (verbatim captions: strong
subject-last effects in the hidden state up to about layer 46, with out_proj the strongest mediator). Layer 36 of 48
in Mamba-1.4B sits at a similar relative depth to their late site (their exact late-band layer range comes from a
summary of the paper I could not verify word for word, so it is not quoted here).
Not in their work, as far as the text read shows: swapping the recurrent state itself, carrying across a long neutral
filler (they use short prompts), the same layer profile for a described and a named entity, and channel-level
localisation (007).
