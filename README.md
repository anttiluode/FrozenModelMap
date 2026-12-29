# FrozenModelMap

**Where two frozen language models keep things.** A synthesis of the preregistered experiments of 26–29 December 2026 on Qwen3-1.7B (and SmolLM2, Pythia) and Mamba-1.4B, run on one RTX 3060.

- [PAPER.md](PAPER.md): the map, with sources, failed predictions, limits and related work.
- `figures/1_few_units.png`: the common shape. A few units carry the effect, and matched random units carry none.
- `make_figure.py`: draws it. The values are typed in from the source reports; none is computed.

Status: a local draft, not pushed. Revised after experiment 009 finished: the forget-gate explanation of how Mamba holds the fact did not survive its causal test (PAPER.md section 4.4).
