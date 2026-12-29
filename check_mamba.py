"""Recompute the Mamba-1.4B mechanism numbers of PAPER.md section 4.4 from lab/data, CPU only.

The built-in decay parameter A_log of layer 36 is not redistributed here. It is read from the
public checkpoint state-spaces/mamba-1.4b-hf (pinned revision below). If the checkpoint is not in
your local Hugging Face cache, run with --download to fetch the one shard that holds it (a few GB),
or run without it: the numbers that need A are then skipped.

Also writes the data block that companion.html draws its curves from (between the /*DATA*/ and
/*END*/ markers). That block uses only lab/data, not the checkpoint.
Run from this folder: py -3.13 check_mamba.py [--download]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = "state-spaces/mamba-1.4b-hf"
REVISION = "6e46eae61c27280517feef46f536d16b91076f08"
KEY = "backbone.layers.36.mixer.A_log"

here = Path(__file__).parent
d = here / "lab" / "data"
top = np.array(json.load(open(d / "selection_007.json"))["rank_top512"][:128])
rest = np.setdiff1d(np.arange(4096), top)
L = np.load(d / "logret_layer36.npy").mean(0)            # (4096, 16) log retention A x sum(step) over 30 filler tokens, mean over 12 items
F = 30
S = set(top.tolist())


def overlap(score):                                       # higher score = slower
    return len(S & set(np.argsort(-score)[:128].tolist()))


def load_A():
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        only_local = "--download" not in sys.argv
        idx = json.load(open(hf_hub_download(REPO, "model.safetensors.index.json", revision=REVISION,
                                             local_files_only=only_local)))
        path = hf_hub_download(REPO, idx["weight_map"][KEY], revision=REVISION, local_files_only=only_local)
        with safe_open(path, "np") as g:
            return -np.exp(g.get_tensor(KEY).astype(np.float64))
    except Exception as e:                                # no cache, no network, or packages missing
        print("A_log not available (%s): skipping the numbers that need A. Use --download." % type(e).__name__)
        return None


for n in (5, 7, 14):
    print("dim %2d  kept after 30 tokens, median: top128 %.3f  rest %.4f" % (
        n, np.median(np.exp(L[top, n])), np.median(np.exp(L[rest, n]))))
print("overlap of the causal 128 with the 128 slowest channels (chance ~4):")
print("  retention, slowest dim           ", overlap(L.max(1)))
print("  retention, mean log              ", overlap(L.mean(1)))
print("  retention, arithmetic mean       ", overlap(np.exp(L).mean(1)))

A = load_A()
if A is not None:
    sumdelta = (L / A).mean(1)                            # one step per channel, shared by its 16 dims
    print("step per filler token, median: top128 %.4f  rest %.4f  ratio %.2f" % (
        np.median(sumdelta[top]) / F, np.median(sumdelta[rest]) / F,
        np.median(sumdelta[rest]) / np.median(sumdelta[top])))
    for n in (5, 7, 14):
        print("dim %2d  |A| median: top128 %.1f  rest %.1f" % (n, np.median(-A[top, n]), np.median(-A[rest, n])))
    print("  summed step (smallest)          ", overlap(-sumdelta))
    print("  built-in |A|, slowest dim        ", overlap(-(-A).min(1)))
    print("  built-in |A|, mean over dims     ", overlap(-(-A).mean(1)))

t = np.load(d / "trace_layer36.npz")
print("009 C: entity/neutral filler step, top128, per-channel median %.3f" % np.median(
    t["entity_filler"][top] / t["neutral_filler"][top]))

# companion.html data: per-token log retention rates of the 128 carrying channels (for the
# speed-up slider), and the median curve of the other 3,968 channels. The curves assume a constant
# rate between the measured endpoints (0 and 30 tokens) and leave out new writes.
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
