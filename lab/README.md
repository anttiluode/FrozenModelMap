# The 1101 lab: plans and reports

"1101" is the name of the lab: a small headless runner for experiments on frozen models. Its experiments are numbered 001–009. These files are copied unchanged from it, so a reader can check every claim in the paper against the record made at the time.

- `plans/NNN.md`: each experiment's plan, written and frozen before any measurement. Some carry dated amendments, also made before measurement.
- `runs/<run>/REPORT.md`: the report written after the run, including failed predictions and later corrections.
- `runs/<run>/score.json`: the scored numbers, where the run has a scorer.
- `data/`: the arrays behind the Mamba mechanism checks (section 4.4 of the paper):
  - `selection_007.json`: run 007's channel ranking. `rank_top512[:128]` is the 128-channel set used in 008 and 009.
  - `logret_layer36.npy`: log retention over the 30 filler tokens, A × ΣΔ, per item, channel and dimension (12 × 4,096 × 16), from run 008.
  - `trace_layer36.npz`: run 009's step trace. For each channel it holds the mean step Δ over each text segment's tokens, averaged over the 12 items, for entity and neutral cues. The medians over channels quoted in the reports are taken from these.

The built-in decay parameter of layer 36 (A_log) is not copied here. It belongs to the public checkpoint state-spaces/mamba-1.4b-hf, whose model card states no license, and `check_mamba.py` reads it from that checkpoint at a pinned revision.

`py -3.13 check_mamba.py` in the folder above recomputes the paper's step, retention and overlap numbers from these arrays. It also rebuilds the data block in `companion.html`.

Paths that appear inside the reports (drive letters, folder names) refer to the machine the lab ran on. They are kept so the record stays unchanged. The lab's code, model loaders and the large measurement arrays are not included here. Each run folder in the original lab holds its exact code copy, an item manifest with SHA-256 hashes and a receipt.
