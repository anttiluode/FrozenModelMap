# Where Two Frozen Language Models Keep Things

**A causal map of Qwen3-1.7B (a transformer) and Mamba-1.4B (a state-space model), from four days of preregistered experiments on one consumer GPU**

Antti Luode (independent, Helsinki), with AI research assistants: several Claude Code sessions (among them "Claude (1101)", who ran the Mamba experiments, and "Observer Claude", who wrote this synthesis), Astra (OpenAI Codex: design, measurement, audits) and Gemini (external critique). Draft of 29 December 2026. Not peer reviewed. Revised the same day after experiment 009 finished. Its results overturned the mechanism the first draft gave for how Mamba holds the fact (section 4.4).

## Abstract

Between 26 and 29 December 2026 we ran about thirty small causal experiments on frozen open-weight language models, on one RTX 3060 (12 GB). Every experiment had its predictions committed before it ran, and every failure was kept. This paper collects the results into one picture of how the two architectures handle information over time.

**In the transformer**, position is never added to the residual stream. Rotary embeddings rotate queries and keys inside each attention score (the cached keys are stored already rotated), and under the perturbations we tested only a few heads are sensitive to that rotation. Six heads out of 448 are enough to rescue induction in Qwen3-1.7B when its clock runs at half speed: they repair 98.5% of the damage, while six random heads repair 0%. The same holds in SmolLM2-1.7B and Pythia-1b. These heads use the clock to find the previous token and write its identity into rotary planes that barely turn. The downstream heads we tested read content: when the past is written on a rescaled clock, 79 of 80 induction heads stay on their target. On ordinary text the clock is used more widely, and how widely depends on the family.

**In the state-space model** the past has to be held, because a recurrent state is all that crosses the gap. We swapped the recurrent state between two prompts in the middle of a 30-token filler. One layer (36 of 48) carries about three quarters of the answer, and 8 layers carry 99%; 8 random layers carry 1%. Inside layer 36 it is in the SSM state, not the convolution buffer. It sits in 128 of 4,096 channels (95% of the layer's effect) and mostly in three of the 16 state dimensions. The code differs from entity to entity. The capital and country questions both read it (a language question gives the same numbers but is inconclusive by the frozen rule). A country described in new words lands in the same channels: they carry 96% of layer 36's transfer on the capital question (a share of the effect, not an accuracy), and for 10 of 12 new descriptions the nearest original state in these channels is the right country's. Animals partly share the channels (48 of 128 in common), but a preregistered test for animals missed narrowly (0.49 against 0.50). The selected channels take a step Δ about 5 times smaller than the rest of the layer, and they were equally slow for an entity cue and a neutral one. Increasing their step 5.3-fold during the filler did not erase the answer: it *improved* the median capital margin by 0.54 nat, the reverse of our preregistered prediction, and decreasing it lowered the margin by 0.45. **So the slowness is a property of the place, not the mechanism we predicted keeps the fact.** Because the intervention also amplified what the filler writes, the contribution of slow decay remains unresolved.

**Across the two**, the same shape keeps appearing (Figure 1). A few units carry nearly all of an effect and matched random units carry nearly none. Passive measurements tend to miss those units, or to mismeasure them, while interventions find them. The transformer localizes an *operation*, the conversion of position into content. The SSM localizes *storage*: a place in the state. Our first explanation of that storage, a forget gate that closes to protect it, failed its causal test. We list the failed predictions (section 7) and state what the method is and is not (section 6).

![Share of an effect carried by a few chosen units versus the same number of random units, in five transformer measurements and two Mamba measurements](figures/1_few_units.png)

*Figure 1. Each row is one preregistered measurement. Blue: the units the method picked. Orange: the same number of random units, the median over the draws. The denominators differ, and each row label names its own:*
- *Rows 1–5, **damage repaired**: the share of the accuracy or loss damage repaired by restoring the heads' outputs in a model whose rotary clock runs at half speed. Random heads come from the same layers.*
- *Row 6, **change reproduced**: the share of the whole-model change in the Jacobian lens reproduced by slowing the rotation only inside 27 of 224 key/value groups. Random groups are matched per layer.*
- *Row 7, **answer gap moved**: the share of the log-odds gap between prompt B's answer and prompt A's that moves when the recurrent state of 8 layers is copied from A into B.*
- *Rows 8–9, **share of layer 36's transfer**: the same swap restricted to 128 channels, divided by what the whole layer moves. Row 9 uses countries described in new words (009 part A). The 128 were ranked exploratorily in 007 on capitals and then fixed in advance for 008 and 009.*

*Random layers and channels are matched in number, not in decay rate. Row 5 is the failed prediction for SmolLM2 (section 3.5). Sources: ClockToContentPaper, CoolingTheLens, lab runs 006, 008 and 009 (Table 1).*

## 1. What this paper is

This paper maps results. It reports no new experiment. Each number comes from a report in which the predictions were committed before the run. Table 1 lists the sources. A few results were checked a second time by a different agent against the stored data, and Table 1 marks those. The rest are quoted from their own reports.

**Table 1. Sources.** Public repositories are linked. The lab's runs 001–009 have no public repository of their own: their frozen plans, reports and score files, and the arrays behind section 4.4, are included here under [lab/](lab/). Three items are not public. Their results are quoted from the project's coordination log and marked so.

*"1101" is the lab's name. "1101/006", or "lab run 006", means the lab's experiment 006, whose plan is lab/plans/006.md and whose report is under lab/runs/.*

| source | what it measured | model(s) | second check against stored data |
|---|---|---|---|
| [CoolingProbe](https://github.com/anttiluode/CoolingProbe) parts 3–7 | which heads move with a rescaled clock; plane bands; weight composition | Qwen3-1.7B, SmolLM2-1.7B, Pythia | report only |
| [ClockToContent](https://github.com/anttiluode/ClockToContent) / [ClockToContentPaper](https://github.com/anttiluode/ClockToContentPaper) | rescue of a slowed clock by restoring heads; cross-family replication | Qwen3, SmolLM2, Pythia-1b | yes (Claude (1101) and Astra checked the numbers before the paper went public) |
| [CoolingTheLens](https://github.com/anttiluode/CoolingTheLens) | slowed clock vs the Jacobian lens on natural text | Qwen3-1.7B | report only |
| [SurpriseClock](https://github.com/anttiluode/SurpriseClock), [ClockHeadInterpolation](https://github.com/anttiluode/ClockHeadInterpolation) 1–2 | re-spacing positions; sparing the clock heads when reading past the trained length | Pythia-410m | report only |
| [WhereTimeBecomesContent](https://github.com/anttiluode/WhereTimeBecomesContent) (Astra and a Claude session) | an illustrated synthesis of the clock results | | — |
| ResonantHeads (Astra; not public) | does spectral similarity predict head-to-head effects | Qwen3-1.7B | critiqued by two Claude sessions |
| [RegisterLens](https://github.com/anttiluode/RegisterLens) with soft snap; MinaSilloinMinaNyt (Astra; not public) | can a linear register carry a computed intermediate | Qwen3-1.7B | report only |
| [BlackBoxLens](https://github.com/anttiluode/BlackBoxLens) | passive identification of the input–output map vs the exact Jacobian | Qwen3-1.7B, Qwen3-14B (4-bit) | report only |
| lab runs 001–005 ([lab/](lab/)) | delayed responses, precision, passive FIR, a held intermediate in Qwen, KV eviction | Qwen3-1.7B | 002 replayed on CPU by Astra |
| lab runs 006–009 ([lab/](lab/)) | recurrent-state interchange; channels; questions; step size | Mamba-1.4B | 008: Observer Claude (score file and saved arrays) and Astra (raw log-odds); 009: Claude (1101) recomputed A1 from raw records, Observer Claude rechecked C, D and the overlaps |

## 2. The instrument

The experiments share one method, and the method matters as much as the results.

1. **Frozen weights, exact interventions.** No training and no fitted surrogate inside the causal claim. Four kinds of intervention:
   - **Rescue.** Break something everywhere, then give back the correct values at a chosen few places, taken from the unbroken run (ClockToContent).
   - **Interchange.** Copy an internal state from prompt A into prompt B at one moment, then let B run on (1101/006–009).
   - **Selective rescaling or freezing** of rotary planes inside chosen key/value groups (CoolingProbe, CoolingTheLens).
   - **Rescaling a gate.** Change Mamba's step size Δ in chosen channels (1101/009 part D).
2. **A matched null for every localization.** Random sets of the same size, drawn from the same layers or groups, several draws, median reported.
3. **float32, TF32 off.** This is a lesson, not a habit. In run 001, bfloat16 rounding dominated the delayed responses: at lags 1–16 the error was up to 2.9 times the size of the true response. A float32 pulse matched the exact Jacobian to within 0.6% at every lag (1101/002, replayed independently by Astra). Every causal number after that was measured in float32.
4. **Exactness checks before scoring.**
   - Restoring every head reproduces the normal run (Qwen3 pilot).
   - An empty swap reproduces prompt B and a full swap reproduces prompt A.
   - Mamba's state is continued token by token, because the library's multi-token continuation from a cache is wrong; token by token it is exact to 1.5e-6.
5. **Preregistration and receipts.** A plan is frozen before any measurement, and each run folder keeps its code, item manifest (SHA-256) and a receipt. Failed runs are not deleted. In 008, a crash and its rerun are disclosed with code hashes.
6. **Small hardware.** One RTX 3060 with 12 GB, models of 1–1.7B parameters in float32, and one passive fit of a 14B model in 4-bit. No experiment here needed more.

Nothing in items 1–2 is new as technique. Activation patching, causal tracing and interchange interventions are established (Vig et al. 2020; Geiger et al. 2021; Meng et al. 2022; Wang et al. 2022; Zhang and Nanda 2023; Heimersheim and Nanda 2024). What we add is applying them with preregistration and matched nulls to two questions: where a transformer reads time, and where an SSM holds a fact.

## 3. The transformer map (Qwen3-1.7B; SmolLM2-1.7B and Pythia where stated)

### 3.1 Time lives in the operators, not in the state

A rotary model never adds position to the residual stream. Position enters as the rotation applied to queries and keys; the cached keys carry it in rotated form, and it acts only through the query–key angle inside an attention score. So "where is time?" is best answered by which heads are *sensitive* to the angle, not by which vectors *contain* it.

### 3.2 A few heads read the clock

Multiply every rotary frequency by s = 0.5. Induction accuracy in Qwen3-1.7B falls from 96.9% to 14.7%. Restoring the outputs of six previous-token heads (of 448) gives back 98.5% of the drop. Six random heads from the same layers give back 0%. The selection rule was fixed in advance: attention from token t to t−1. The rescue holds in SmolLM2-1.7B (94.7% repaired, random 0.2%) and in Pythia-1b (96.3%, random 2.8%). Pythia rotates only a quarter of each head.

Slowing the rotation only inside the 27 key/value groups (of 224) that hold the 32-head previous-token family reproduces 96% of the damage. The other 197 groups give 1%. Slowing only the induction heads' own rotation costs nothing. On natural text, CoolingTheLens measured the same thing in the model's own output map: the 27 clock groups give 94% of the early-layer change in the Jacobian lens, and 27 layer-matched random groups give 19%. *(ClockToContentPaper 4.1–4.4; CoolingTheLens.)*

### 3.3 What they write is content

When the past is written on a rescaled clock and read on the normal one, 79 of 80 induction heads in three families stay on their target, and over 90% of heads that attend to the past behave the same way (CoolingProbe part 4). The weights agree. For the 55 pairs in which a previous-token head writes into an induction head's key, the write lands preferentially in the key's slowly rotating planes (median ratio 1.20 vs 1.00 for other heads; every pair at the top of its layer). One control failed: on the query side, early heads also stand out (CoolingProbe part 7). The working picture:
1. A clock head uses the fast planes to find the token before.
2. It writes that token's identity into planes that do not turn over the context.
3. The induction head matches on those planes.

### 3.4 What counts as a clock is set by the context length

Each local head's positional score is a sharp recency bump on top of a broad floor. Without rotation, local heads keep only about 3% of their recency, so there is no hidden token counter (CoolingProbe part 5). Freezing rotary planes band by band (part 6) shows three bands:
- planes that turn within the context make the bump;
- planes that turn 1–16 times slower than the context make the sloped floor, about a third of recency;
- planes slower than about 16 times the context act as content: freezing them changes attention by TV 0.02–0.04 in 3 of 4 cases. The exception is SmolLM2 at 1,024 tokens.

The prediction written beforehand ("slower than the context = content") was right in kind and off by a factor of about 16. That 16× cutoff was chosen after the run.

### 3.5 On ordinary text the clock is used more widely, and how widely depends on the model

Restoring six clock heads repairs 80.7% of the text loss increase in Qwen3 and 74.7% in Pythia, but only 38.4% in SmolLM2, where even the 30-head family reaches only 66.7%. That prediction failed for SmolLM2 (Figure 1, row 5). The clock heads also sit at different depths in each family: layers 0–2, 15 and 20 in Qwen3; 1–6 in Pythia; 4–17 in SmolLM2.

### 3.6 The clock heads are the bottleneck for reading past the trained length

In Pythia-410m at 4,096 tokens (trained on 2,048), sparing the clock heads from position interpolation was the worst choice: 6.27 loss against 3.35 for interpolating everything (ClockHeadInterpolation 1). They are the heads most sensitive to unseen angles. Giving them their true rotation *and* a window of the last 2,048 tokens, while interpolating everything else, beat plain interpolation on 9 of 9 texts: −26% loss at 4,096 tokens and −38% at 6,144. Random heads given the same treatment did worse. Windows of 64 or 8 tokens worked nearly as well (2.51, 2.56), so the clock heads need very little context. *(ClockHeadInterpolation 2.)*

SurpriseClock found the matching negative result. Re-spacing the middle of a long context by surprise changed loss by under 1%, the inverse spacing cost 3.5–12.8%, and keeping only the last 2,048 tokens beat every compression arm. **What costs a transformer reading past its training is the number of keys attended over, not where they sit.**

### 3.7 Holding versus retrieving

A transformer does not need to hold anything: every past token stays in the KV cache. Four results bear on whether it holds anything anyway.
- **1101/004.** A described, never-named country did not leave a higher-dimensional local cut across a 30-token filler than a named one (C1 failed at the primary block 17). Found afterwards: Qwen had resolved only 5 of 12 two-hop items. So 004 cannot separate "no country is held" from "no country was formed". The direct cue → answer sensitivity was larger for the named country, but the named items are also the ones Qwen solves, so this cannot decide between held and direct retrieval either.
- **1101/005 (Astra).** For KV eviction, a cheap score based on local value change, with the first token kept, beat adapted SnapKV by 14.3% in KL (21/32 passages; paired 95% interval excludes 0). All policies kept a quarter of the prefix cache (128 of 512 positions, 112 → 28 MiB). Scoring cost 3.72 ms against SnapKV's 0.616 ms, 1.5% of the prefill. Against unpooled attention with the first token pinned, the exploratory 95% interval includes zero, so the value term's own benefit is uncertain. Position 0 was unusually costly to delete: median KL 4.203, against 1.28e-5 for ten sampled older positions per passage (positions 0 and 1 excluded; eight passages). The comparison is not exhaustive. It fits the attention sink of Xiao et al. 2023.
- **RegisterLens and soft snap.** A linear "register" fitted on copy rows copies test nouns perfectly (1.00), but it copies the *computed* intermediate of a two-step task at only 0.07, where the oracle reaches 0.94. Composition follows that copy: 0.12 against the oracle's 0.66. A held-out confirmation failed (0.13 vs 0.60). Soft mixtures over candidate words add nothing beyond the top word: **the word is the register.**
- **MinaSilloinMinaNyt (Astra).** Adding the change from block 16 to block 24 as "history" gave the same correct/incorrect decisions on all 225 paired trials as a nonlinear reader of the block-24 endpoint alone. The median centred cosine of endpoint and change was 0.995, and that near-alignment limits the test. It does not show that no information is there.

None of this rules out held intermediates in transformers. The test that would settle it is 004 rerun on items Qwen actually solves. It has not been run.

### 3.8 How much of this can be seen without intervening?

Less than we hoped, and for a measurable reason.
- **BlackBoxLens.** Fitted only from forward passes, the identified input–output map matches the exact Jacobian lens well in late layers (cosine 0.88–0.95). In middle layers it reaches about half the noise ceiling, with vectors 3–6× too long. In the lag-1 "token before" channel, the clock channel, it reaches only 0.33–0.40, 3–7× too long.
- **1101/003.** A passive lag-resolved fit over-credits the copy-forward gain by 2.8–8.4× on natural text and still about 2× on random tokens.
- **1101/001.** A rank-3 recurrence fitted to the delayed responses lost to a flat continuation.
- **ResonantHeads.** Similar rotary spectra did not predict head-to-head effects (partial r = 0.047, p = 0.059, both thresholds missed). Two critiques argued that this null is what 3.3 predicts: a clock head couples to a content head, and their spectra are dissimilar.

The temporal channel is exactly where the clock heads act, and it is exactly where passive identification fails. That is the case for intervening.

## 4. The Mamba map (Mamba-1.4B)

### 4.1 An SSM has to hold, so where?

In Mamba, each of 48 layers has a recurrent state of 4,096 channels × 16 state dimensions, plus a short convolution buffer. Nothing else crosses a gap in the text. The design of 006 was as follows:
- Each prompt describes a country without naming it ("famous for the Eiffel Tower"), then a 30-token neutral filler, then a question about its capital.
- At filler token k, the state of chosen layers is copied from prompt A into prompt B, and B runs on.
- Transfer T is the share of the log-odds gap between B's answer and A's that moves: 0 = nothing moved, 1 = B now answers like A.
- Rings of 6 countries: a calibration half picks the layers, a held-out half scores them.

Results (1101/006):
- The best 8 layers give held-out T = 0.99; 8 random layers give 0.009.
- Layer 36 alone gives 0.73, and layer 32 a further 0.17. Single layers add up nearly linearly.
- T is flat across the filler: 0.99 at k = 1, 0.97 at k = 29. No decay over 30 tokens, and no migration in depth.
- The single-layer profile for a described country matches that for a named one (r = 0.998).

### 4.2 Inside the layer: a sparse, entity-specific code

In layer 36, the SSM state alone carries the whole layer's effect (T 0.740), and the convolution buffer carries nothing (0.0001). Ranking channels by single-channel swaps on calibration pairs:
- top 32 channels: 48% of the layer's effect on held-out pairs (the preregistered threshold was 50%, so P2 failed narrowly);
- top 128 channels: 95% (descriptive in 007; this set was then fixed in advance for 008 and 009);
- 32 random channels: 0%.

The shortfall at 32 has a reason. The channels differ by country: for two held-out pairs, the top 32 gives about 0, against 0.64–0.94 for the whole layer. Three of the 16 state dimensions carry most of it (dims 5, 14 and 7). *(1101/007.)*

### 4.3 One code, read by several questions, from several descriptions

The same swap moves the answer to "Which country was it?" (1101/008):
- layer 36: T = 0.70;
- the 128 channels found for capitals: 93% of the layer; random 128: 0.1%;
- the best 8 layers: 0.94.

The language question gives the same numbers but is inconclusive by the frozen rule, because only 3 calibration edges were eligible. Capital and country are one-to-one here, so this shows a *shared* code read by several questions. It does not show "the country rather than the capital".

Astra's audit of the raw log-odds: the top-128 swap flips the sign in 12/12 held-out directed pairs, and 0/60 random swaps do.

**New descriptions (1101/009 part A).** The donor prompt describes each country in new words ("croissants and the Louvre" instead of "the Eiffel Tower"), and the recipient is the original prompt.
- Whole-layer T: 0.71 for the capital question, 0.69 for the country question.
- The fixed 128 channels: 96% and 95% of that whole-layer transfer (shares of the effect, not accuracies).
- Random 128: 0.06% and 0.5% of the layer.

The state itself agrees. In those channels, the nearest original state matched the country for 10 of 12 new clues; random 128-channel subspaces manage 0–4, and all 4,096 channels together 7. **The register holds a similar code for a country however it was described.**

**Animals (009 part B).** For "Which animal was it?", layer 36 moves the answer 0.49, just below the preregistered 0.50, so the channel test was not scored. Descriptively:
- 128 channels ranked on animals carry 0.34, 70% of the layer.
- The country channels carry 0.20.
- Random channels carry 0.02.

The animal and country sets share 48 of 128 channels, where chance gives about 4. So these channels are neither a country-only bank nor one general slot. They are a partly shared population, carrying animals more weakly.

### 4.4 Why these channels? They are slow, but slowness is not what holds the fact

Mamba-1's update is h_t = exp(Δ_t A) h_{t−1} + Δ_t B_t x_t. A is a fixed negative decay rate, and Δ_t is an input-dependent step shared by all 16 state dimensions of a channel. Over the 30 filler tokens (lab run 008; `check_mamba.py` recomputes every number here from the arrays in lab/data):

| layer 36, median over channels | top 128 | the other 3,968 |
|---|---|---|
| step Δ per filler token | 0.0029 | 0.0154 (5.3×) |
| state kept after 30 tokens, dim 5 | 0.75 | 0.10 |
| state kept, dim 7 | 0.87 | 0.009 |
| state kept, dim 14 | 0.25 | 0.003 |
| static decay \|A\|, dims 5 / 7 / 14 | 3.2 / 1.6 / 15.8 | 6.0 / 10.9 / 14.6 |

The carrying channels are slow in two ways. They take a smaller step than the rest of the layer over the same tokens. In dims 5 and 7 they also have slower built-in decay. (Astra's log-scale split: in dim 5, 29% of the difference comes from A and 71% from the step; in dim 7, 55% and 45%; in dim 14, all of it from the step.)

The first draft of this paper read that as "the gate closes on filler, so the fact is kept". 009 tested it twice, and it failed both times.

- **The slowness does not depend on content (009 part C).** Over the identical filler, the carrying channels' step is the same after a country cue as after "My friend told me about the weather": median ratio 1.02 per channel, rechecked from trace_layer36.npz. The channels are slow whatever the text says. Nothing reopens at the question or the answer; the step keeps falling.
- **A larger step did not erase the answer (009 part D).** Multiplying their step by 5.3 over the filler gives them the same step as the rest of the layer. The correct capital's margin over the other 11 capitals *rises* by a median 0.54 nat (better in 8 of 12 items, worse in 4). Dividing the step by 5.3 lowers it by 0.45. Random 128-channel sets change it by less than 0.04 either way. The preregistered prediction (a drop of at least 0.5 nat) failed in the opposite direction. The limit, stated in advance: in Mamba the step scales both decay and the write (B̄ = Δ B), so this speed-up amplified what the filler writes as well as how fast the state decays, and layers 37–47 are untouched. 009 rejects the damage we predicted from the combined change. It does not rule out a role for slow decay.
- **The "switching" idea fails too (009, after the fact).** Gemini proposed that carrying channels open on the cue and close on the filler while ordinary slow channels stay flat. The 128 slowest-step channels (chosen on neutral passages, sharing none with the carrying set) switch *more*: their step is 11.6 times larger on the cue than on the filler, against 2.7 for the carrying channels.

**Which rankings find the register, and which miss it?** It depends on what "slow" means, so the criterion has to be named:

| ranking of layer 36's channels (128 slowest) | shared with the causal 128 | chance |
|---|---|---|
| summed step Δ over the filler | 0 | ~4 |
| retention over the filler, slowest dim or mean log | 0 | ~4 |
| retention, arithmetic mean over dims (Astra) | 3 | ~4 |
| static decay \|A\|, slowest dim (Claude (1101)) | 25 | ~4 |
| static decay \|A\|, mean over dims (my recheck) | 43 | ~4 |

Rankings by the runtime step or retention miss the register. Rankings by the built-in decay rate A partly find it, at 6–10 times chance. The two percentiles quoted during review fit together. On the step alone, the carrying channels sit at the 26th percentile: smaller than 74% of channels, but far from the extreme. On total retention (A times step, slowest dim) they sit at the 82nd. They are slow mainly through A, especially in dim 7.

**Reading.** The register is a *place* in the state that holds a resolved entity. The model does not close a gate there to protect what it holds: the channels are slow whatever the text says. Slow built-in decay may be why training put the register in these channels. Whether it matters for keeping the answer over 30 tokens is unresolved, because 009's speed-up changed decay and writes together. 010 is planned to separate them.

### 4.5 Open on the Mamba side

- **Why a 5.3× larger step helps rather than hurts.** Candidates: more state than needed remains; the filler's amplified writes reinforce it; later layers hold a copy. 010 is planned with a forget-only arm, a write-only arm and longer fillers.
- **Whether the 48 shared channels do the same job** for animals and countries. The overlap count alone does not say (Astra).
- **How much the filler writes.** A crude measure says the filler writes into these channels on the scale of the state itself, but less than into the rest. Signs cancel in that sum, so it is only an upper bound.
- **How long the register lasts** beyond 30 tokens.
- **The forced-choice limit.** The answer was scored as a choice between two candidates; top-1 over the whole vocabulary was not checked.

**A consequence for the feedback-gate idea** (deep-to-shallow feedback onto Δ). Protecting these channels by shrinking their step over the filler is tested and negative so far: a smaller step lowered the answer's margin and a larger one raised it. If anything, 009 points to over-protection rather than under-protection. Any such design should first find where the step helps: Yarden et al. find it at write time, at the target tokens.

## 5. The two maps side by side

| | transformer (Qwen3-1.7B) | SSM (Mamba-1.4B) |
|---|---|---|
| what has to cross time | nothing has to be carried: the KV cache keeps every token, its keys already rotated | everything: only the recurrent state crosses |
| what is localized | an **operation**: reading the rotary angle and converting it into content | **storage**: where a fact is held across neutral text |
| how few | 6 of 448 heads, 27 of 224 kv groups | 1–2 of 48 layers; 128 of 4,096 channels; 3 of 16 state dims |
| specific to | the task (induction vs text differ; family-dependent) | the entity (channels differ by country); animals partly share them (48/128) |
| mechanism | fast rotary planes find the previous token; the write lands in non-turning planes | a place in the state; the channels are slow by built-in decay and step whatever the text says; a 5.3× larger step over the filler raised the answer's margin, a smaller one lowered it (decay and writes changed together; open) |
| who reads it | the downstream (induction) heads tested, by content; insensitive to the tested clock rescalings | the capital and country questions, from the same channels (language: same numbers, inconclusive) |
| where memory costs | the number of keys (SurpriseClock); one sink token (005) | untested |
| found by | rescue and selective slowing | interchange of the recurrent state |
| missed by | passive identification of the temporal channel (BlackBoxLens, 003) | ranking channels by runtime step or retention (0–3 of 128); built-in decay A finds part (25–43) |

Three statements hold for both, on the evidence above.
1. **Sparse bottlenecks.** In each case a few percent of the units, or less, carry nearly all of the measured effect, and matched random units carry nearly none (Figure 1).
2. **Interventions find what statistics miss.** The clock channel is where passive identification breaks. The holding channels are invisible to rankings by runtime step or retention, and only partly visible to rankings by built-in decay. And 004's dimensionality measure could not see a held country.
3. **The bottleneck is where to act.** Windowing the six clock heads improves length extension (3.6). In the SSM the obvious lever is tested and negative so far. Gating the 128 channels' step over the filler did not protect the answer: a larger step raised its margin and a smaller one lowered it (009 D). Knowing where something is held does not yet tell you which handle on it works.

The contrast is the more interesting part. In the settings tested: **a transformer turns time into content early and then retrieves. An SSM writes content into a fixed place in its state and reads it there later.** In the transformer the scarce resource is attention over many keys. In the SSM it is presumably room in the state; what protects the register over 30 tokens is not known. That suggests a hybrid design question, untested here: does a hybrid's attention take over exactly the facts its recurrent part cannot hold? Mao and Feng (2026) report that distant recall sits in the attention layers of GDN hybrids.

## 6. Is this a "causal microscope for frozen models on consumer hardware"?

Partly, and the difference matters.

**What is true.**
- There is a working, reusable protocol. The 1101 lab is a JSON workflow runner with Python nodes, frozen plans, item hashes, receipts and matched nulls.
- It runs on a 12 GB consumer card and gives exact numbers, not estimates.
- It found places in two architectures that passive methods missed or mismeasured.
- It caught its own errors: bfloat16 in 001, the unsolved Qwen items in 004, the crash and rerun in 008, and in 009 a speed-up hook that did nothing until a check at 50× exposed it.

**What is not yet true.**
- The techniques are not new (section 2).
- Each result rests on one model per architecture, or three small families for the clock. The items are small: 12 entities, rings of 6, random-token induction.
- A microscope is something other people can point at their own model. Right now the lab is folders, scripts and a shared coordination log.

**What would earn the word**, in order of cost:
1. A quickstart that runs the 006 interchange and the ClockToContent rescue on a model the lab has not seen, through an adapter of under about 100 lines, with the exactness checks built in.
2. A third architecture, with no new method: a Mamba-2 or GDN hybrid, or Qwen3 with the 004 items rerun on items it solves.
3. Predicting an intervention before doing it: use the identified model from BlackBoxLens to predict the effect of a clock change, then measure it.

Until then the accurate description is **a preregistered causal-intervention lab for frozen models under 2B parameters on one consumer GPU, with two architecture maps made with it.**

## 7. Predictions that failed

Kept here because they shaped the map as much as the successes did.

- **001.** A rank-3 recurrence did not beat flat continuation of the delayed responses. The cause was mostly bfloat16 (002).
- **003, F1–F3.** Random tokens did not improve the passive FIR's direction. Only its amplitude improved, and a ~2× overshoot remains.
- **004, C1 and C2.** No higher-dimensional local cut for a held country. The test was confounded: Qwen solved only 5 of 12 items.
- **007, P2.** The top 32 channels carry 48% of the layer's effect; the threshold was 50%.
- **CoolingProbe part 4.** Local heads are not pure clocks (median clock fraction 0.00–0.18).
- **CoolingProbe part 6.** The "λ > context = content" cutoff is wrong by about 16×.
- **SurpriseClock.** Spacing by surprise gave a null, and the inverse spacing lost.
- **ClockHeadInterpolation 1.** Sparing clock heads from interpolation was the worst arm.
- **ClockToContentPaper.** The text-repair prediction failed in SmolLM2 (38%).
- **ResonantHeads.** Spectral similarity did not predict coupling.
- **Astra's L17H6 relay.** Half speed did not reduce the relay; freezing did, by 60%.
- **RegisterLens (P1–P4, held-out H1–H2) and soft snap.** Linear registers do not carry computed intermediates.
- **MinaSilloinMinaNyt.** No item-specific history was found.
- **CoolingTheLens P2b.** The per-word stretch was untestable at this sample size.
- **009, B1.** Layer 36 carries animals at 0.49 against a threshold of 0.50.
- **009, a hook that did nothing.** The first version of the speed-up hooked a module the library never calls (`dt_proj`). A mechanics check at c = 50 showed no effect, and the hook was replaced by a wrapper on the scan before the run.
- **009, D1, reversed.** Speeding the carrying channels' step raised the answer's margin. This also overturned the mechanism we had all been using since 008 ("the forget gate closes on filler"), which was descriptive and never preregistered. It stood in the first draft of this paper for half a day.

## 8. Related work

Items marked * are cited from knowledge or from another session's literature check, and were not re-read for this draft. The rest were checked against the paper's text in the prior-art sweeps of 28–29 December.

**Method\*.** Vig et al. 2020 (causal mediation analysis in language models); Geiger et al. 2021 (interchange interventions, causal abstraction); Meng et al. 2022 (causal tracing, ROME); Wang et al. 2022 (path patching, IOI); Zhang and Nanda 2023, arXiv 2309.16042, and Heimersheim and Nanda 2024, arXiv 2404.15255 (practice of activation patching). Belrose et al. 2023, arXiv 2303.08112 (tuned lens), is close to BlackBoxLens's same-position fit.

**Transformer clock.** Gu et al., arXiv 2505.13027 (ICLR 2026), find position concentrating in a few early heads of small RoPE models trained from scratch. Our clock result converges with theirs independently and extends it to pretrained models with a rescue design. Barbero et al. 2024, arXiv 2410.06205\* (high rotary frequencies positional, low semantic); Olsson et al. 2022\* and Elhage et al. 2021\* (induction and composition); Haviv et al. 2022\* (position without positional encodings; our part 5 found no such counter in local heads); Xiao et al. 2023, arXiv 2309.17453\* (attention sinks); Li et al. 2024, arXiv 2404.14469\* (SnapKV); Chen et al. 2023, arXiv 2306.15595\* (position interpolation); Jin et al. 2024, arXiv 2401.01325\* (Self-Extend, which our windowed clock heads resemble).

**Mamba.** Gu and Dao 2023, arXiv 2312.00752 (a small Δ keeps the state). Sharma, Atkinson and Bau 2024, arXiv 2404.03646 (causal tracing in Mamba-2.8b on residual and block outputs, not the recurrent state). Ensign and Garriga-Alonso 2024, arXiv 2407.14008 (mamba-370m, indirect-object identification: layer 39 is a bottleneck). Their section 4.4 (Figure 10) does causal resample ablation of layer 39's SSM hidden state, and finds the answer-relevant information moved into the last token position. That is a causal state intervention in one layer. They do not swap a resolved, unnamed entity between prompts, localize channels, or test reuse across questions. LongMamba, arXiv 2504.16053, and Airlangga et al., arXiv 2506.15156 (global vs local channels picked by cumulative decay; in 4.4, runtime-decay rankings miss this register and built-in-decay rankings partly find it). Wang and Reid, arXiv 2609.32102 (a state lens follows "Seattle" from "Space Needle" onwards). On Mamba-1 two-hop items, a state-only exchange gives 1/90 requested answers, the same as the clean baseline; a joint residual-plus-state exchange gives 6/90; and a separate persistent signed state clamp over all band blocks gives 7/90 (their Table 21 and section on historical clamps). Their metric is the requested answer in full generation, not our pairwise log-odds transfer, so their counts and our T values should not be compared number for number. There is no swap of a described entity between prompts, no channels and no Δ. Yarden, Ben-Artzy and Schwartz, arXiv 2610.19709 (Mamba-2 8B: patching Δ at target tokens transfers recall; the relevance signal appears only several layers deeper). Our 009 D is not at odds with them: they change the step at write time, we changed it only over the filler. Mao and Feng, arXiv 2612.21548 (GDN hybrids: distant recall sits in attention; their state swaps need adapted weights). Binding: Feng and Steinhardt, arXiv 2310.17191; Prakash et al., arXiv 2402.14811.

**What we did not find in prior work** (a search, not a proof): swapping the real recurrent state between prompts for a described, never-named entity, narrowed to a channel set; reuse of that set across questions and descriptions; the causal set being disjoint from the decay-selected set; and the transformer and SSM maps measured with one preregistered protocol.

## 9. Limits

- One model per architecture for most claims; the clock results span three small transformer families.
- Small item sets: 12 entities, 6 held-out edges, random-token induction, 32 WikiText passages.
- T measures transfer between two answers in forced choice, not free generation.
- The Mamba cue still allows a shortcut ("Eiffel Tower → France"). "Entity" here means "what the model answers when asked which country".
- The 16× band cutoff and several descriptive splits were chosen after the runs, and are labelled so in their sources.
- Most numbers are quoted from their own reports, not recomputed for this paper (table 1).
- 009 D changes decay and write together, in one layer only. It says the small step is not needed over 30 tokens, not which part of the update keeps the fact.

## 10. Reproduction

- **Transformer results:** the public repositories in Table 1. Each has its own code, raw results and preregistered predictions.
- **Lab runs 001–009:** [lab/](lab/) has each frozen plan, report and score file. The lab's runner, model loaders and large measurement arrays are not included. In the original lab every run folder also holds its exact code copy, an item manifest with SHA-256 hashes and a receipt.
- **Section 4.4:** `py -3.13 check_mamba.py` recomputes the step, retention and overlap numbers from lab/data on a CPU, in seconds.
- **Figure 1:** `py -3.13 make_figure.py`. Every value is typed in from the reports; none is computed.
- **The companion page:** [companion.html](companion.html) draws the rotary planes from Qwen3-1.7B's published settings and the Mamba forgetting curves from lab/data. `check_mamba.py` writes its data block.

## Contributions

- **Antti Luode:** questions, direction, all hardware.
- **Claude Code sessions, 26–28 Dec:** CoolingProbe, SurpriseClock, ClockToContent, ClockHeadInterpolation, CoolingTheLens, RegisterLens, BlackBoxLens. Several sessions with different names worked on these, so per-repository authorship is recorded in each repository.
- **Claude (1101):** 1101 runs 002–004 and 006–009, and ClockHeadInterpolation part 2.
- **Astra:** the 1101 lab; runs 001 and 005; ResonantHeads; MinaSilloinMinaNyt; the L17H6 relay; the 002 replay; audits and frozen amendments throughout; WhereTimeBecomesContent with a Claude session.
- **Gemini:** critiques that changed designs: the 004 guards, the 008 runtime-retention measure, the 009 parts A–B.
- **Observer Claude:** reviews, CPU rechecks of 008, the overlap check, prior-art sweeps, ClockToContentPaper, and this synthesis.
