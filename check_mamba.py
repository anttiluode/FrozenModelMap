"""Recompute the Mamba-1.4B mechanism numbers of PAPER.md section 4.4 from lab/data, CPU only.

Also writes the data block that companion.html draws its functions from (between the
/*DATA*/ and /*END*/ markers), so the page shows these measured values and nothing invented.
Run from this folder: py -3.13 check_mamba.py
"""
import json
import re
from pathlib import Path

import numpy as np

here = Path(__file__).parent
d = here / "lab" / "data"
top = np.array(json.load(open(d / "selection_007.json"))["rank_top512"][:128])
rest = np.setdiff1d(np.arange(4096), top)
A = -np.exp(np.load(d / "A_log_layer36.npy"))           # (4096, 16) built-in decay, negative
L = np.load(d / "logret_layer36.npy").mean(0)            # (4096, 16) log retention over 30 filler tokens
F = 30
sumdelta = (L / A).mean(1)                               # one step per channel, shared by its 16 dims
print("step per filler token, median: top128 %.4f  rest %.4f  ratio %.2f" % (
    np.median(sumdelta[top]) / F, np.median(sumdelta[rest]) / F,
    np.median(sumdelta[rest]) / np.median(sumdelta[top])))
for n in (5, 7, 14):
    print("dim %2d  kept after 30 tokens: top128 %.3f  rest %.4f   |A| top %.1f rest %.1f" % (
        n, np.median(np.exp(L[top, n])), np.median(np.exp(L[rest, n])),
        np.median(-A[top, n]), np.median(-A[rest, n])))

S = set(top.tolist())
def overlap(score):                                       # higher score = slower
    return len(S & set(np.argsort(-score)[:128].tolist()))
print("overlap of the causal 128 with the 128 slowest, chance ~4:")
print("  summed step (smallest)          ", overlap(-sumdelta))
print("  retention, slowest dim           ", overlap(L.max(1)))
print("  retention, mean log              ", overlap(L.mean(1)))
print("  retention, arithmetic mean       ", overlap(np.exp(L).mean(1)))
print("  built-in |A|, slowest dim        ", overlap(-(-A).min(1)))
print("  built-in |A|, mean over dims     ", overlap(-(-A).mean(1)))

t = np.load(d / "trace_layer36.npz")
print("009 C: entity/neutral filler step, top128, per-channel median %.3f" % np.median(
    t["entity_filler"][top] / t["neutral_filler"][top]))

# data for companion.html: per-token log retention rates of the 128 carrying channels (for the
# speed-up slider), and the median curve of the other 3,968 channels
rate = L / F
steps = np.arange(F + 1)
page = {"dims": {}}
for n in (5, 7, 14):
    page["dims"][str(n)] = {
        "top_rates": [float("%.5g" % v) for v in rate[top, n]],
        "rest_curve": [round(float(v), 5) for v in np.median(np.exp(np.outer(steps, rate[rest, n])), 1)],
    }
html = here / "companion.html"
if html.exists():
    s = html.read_text(encoding="utf-8")
    block = "/*DATA*/const MAMBA=" + json.dumps(page, separators=(",", ":")) + ";/*END*/"
    s2, k = re.subn(r"/\*DATA\*/.*?/\*END\*/", lambda m: block, s, flags=re.S)
    if k == 1:
        html.write_text(s2, encoding="utf-8")
        print("companion.html data block updated")
