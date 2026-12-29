# FrozenModelMap

**Where two frozen language models keep things.** A synthesis of the preregistered experiments of 26–29 December 2026 on Qwen3-1.7B (with SmolLM2-1.7B and Pythia) and Mamba-1.4B, all run on one 12 GB consumer GPU.

- [PAPER.md](PAPER.md): the map, with sources, failed predictions, limits and related work.
- [companion.html](companion.html): an illustrated companion. It opens with one worked memory transplant from the lab's run 008, then shows the functions behind the results: the rotary clock's planes, with sliders for context length and clock speed; Mamba's state update, with estimated survival curves drawn between the measured 30-token totals and the speed-up that experiment 009 tested; and the repair and transfer ratios. [Download the standalone HTML](https://raw.githubusercontent.com/anttiluode/FrozenModelMap/master/companion.html) and open it in a browser; Or open it at: https://anttiluode.github.io/FrozenModelMap/companion.html 
- [lab/](lab/): the frozen plans, reports and score files of the lab's runs 001–009, and the arrays behind the Mamba checks.
- `check_mamba.py`: recomputes the paper's Mamba step, retention and overlap numbers from lab/data on a CPU, and writes the companion page's data block. Layer 36's decay parameter is read from the public checkpoint state-spaces/mamba-1.4b-hf at a pinned revision, not redistributed; use `--download` if it is not in your Hugging Face cache.
- `make_figure.py`: draws `figures/1_few_units.png`. The values are typed in from the source reports; none is computed.

Status: a draft, not peer reviewed. It was revised after experiment 009 finished, because the forget-gate explanation of how Mamba holds the fact did not survive its causal test (PAPER.md section 4.4).
