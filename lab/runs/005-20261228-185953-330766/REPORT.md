# 005 · Can a cheap eviction rule protect future predictions?

**Pass** under the frozen criteria. Positive improvement favors the candidate. Mean KL improvement over adapted SnapKV was 14.27%, with 21/32 passage wins. Paired 95% bootstrap interval for SnapKV minus candidate KL [0.003768, 0.067068] nats per prediction. The gates require at least 5% improvement, a positive lower bound, overhead at most 10% and lower mean KL than both pinned controls.

| Policy | Mean KL ↓ | Gold NLL change | Top choice agreement | Median score + gather (ms) |
|---|---:|---:|---:|---:|
| Adapted SnapKV | 0.228576 | +0.158676 | 83.69% | 0.616 |
| Local value change + first token | 0.195957 | +0.112575 | 86.52% | 3.720 |
| SnapKV + first token | 0.228341 | +0.158339 | 83.69% | 0.635 |
| Unpooled attention + first token | 0.208486 | +0.143049 | 85.74% | 0.631 |
| Most recent 128 | 6.438095 | +6.313735 | 33.30% | 0.332 |

Qwen3-1.7B, 32 WikiText-103 test passages, 32 teacher-forced predictions each. Original positions retained. All policies reduced prefix KV tensors from 112 to 28 MiB. Candidate cost was 1.50% of median eager prefill (248.76 ms), 6.04 times SnapKV scoring and gathering. Shared attention materialization is included in prefill. This excludes production kernel integration and measures no generation speedup. Blocks may share articles.

## Which slots matter individually?

Median within-passage Spearman correlation with actual single-slot deletion KL on eight passages. Both gradients use future gold tokens and are retrospective.

| Score | 12 slots | Excluding positions 0 and 1 |
|---|---:|---:|
| mass | 0.706 | 0.570 |
| value | 0.675 | 0.594 |
| cache | 0.871 | 0.830 |
| total | 0.895 | 0.848 |

Detached cache gradient beat attention excluding the first two positions? True. Total uses the block 17 input. The gradients target gold NLL, while the deletion target is distribution KL. Correlation with individual deletions need not predict joint eviction.

Median KL for removing position zero was 4.20323, versus 1.28324e-05 for sampled older positions after the first two. Largest absolute check KL was 1.88e-08.

## Reproduction

Run python report005.py . in the extracted folder for CPU scoring. See 005.md for frozen design and baseline source. For GPU replication with the cached model and dataset, put kv005.py in plugins, 005.md in plans and 005.json in workflows of PerceptionLabAI and run py -3.13 lab.py 005. The receipt gives versions and hashes.

## Exploratory comparison

Against unpooled attention with the first token protected, the candidate won 24/32 blocks. The mean advantage was 0.012530 nats, paired 95% bootstrap interval [-0.000758, 0.025953]. This includes zero. The primary comparison passed, but the added benefit of the value term remains uncertain. The candidate also changes the weighting of attention. A matched score using squared attention odds alone would isolate the value term.
