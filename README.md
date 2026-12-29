# FrozenModelMap

**Where two frozen language models keep things.** A synthesis of the preregistered experiments of 26–29 December 2026 on Qwen3-1.7B (with SmolLM2-1.7B and Pythia) and Mamba-1.4B, all run on one 12 GB consumer GPU.

- [PAPER.md](PAPER.md): the map, with sources, failed predictions, limits and related work.
- [companion.html](companion.html): an illustrated companion. It shows the functions behind the results: the rotary clock's planes, with sliders for context length and clock speed; Mamba's state update and measured forgetting curves, with the speed-up that experiment 009 tested; and the repair and transfer ratios. Download it and open it in a browser. GitHub shows the source, not the page.
- [lab/](lab/): the frozen plans, reports and score files of the lab's runs 001–009, and the arrays behind the Mamba checks.
- `check_mamba.py`: recomputes the paper's Mamba step, retention and overlap numbers from lab/data on a CPU, and writes the companion page's data block.
- `make_figure.py`: draws `figures/1_few_units.png`. The values are typed in from the source reports; none is computed.

Status: a draft, not peer reviewed. It was revised after experiment 009 finished, because the forget-gate explanation of how Mamba holds the fact did not survive its causal test (PAPER.md section 4.4).
