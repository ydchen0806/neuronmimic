"""Compare a second solver's results with the archived atlas or the four aMe12 masks.
Run python validate_solver.py atlas <trial_times.csv.gz> or python validate_solver.py visual <replay.csv>.
"""

from pathlib import Path
import sys, pandas as pd, numpy as np
from argparse import ArgumentParser

ap = ArgumentParser(description=__doc__)
ap.add_argument("scope", choices=["atlas", "visual"])
ap.add_argument("result")
ap.add_argument("--tolerance-ms", type=float, default=0.0001)
a = ap.parse_args()
q = Path(__file__).resolve().parent.parent / "results"
atlas = a.scope == "atlas"
k = (
    ["input", "output", "side", "trial"]
    if atlas
    else ["side", "target", "block", "trial"]
)
v = (
    ["kc_spikes", "target_spikes", "first_kc_ms", "first_output_ms"]
    if atlas
    else ["spikes"]
)
ref = pd.read_csv(q / ("trial_times.csv.gz" if atlas else "replay.csv"))
other = pd.read_csv(a.result)
if atlas:
    ref = ref[ref.input != "aMe26"]
    other = other[other.input != "aMe26"]
b = ref.merge(
    other[k + v],
    on=k,
    how="outer",
    validate="one_to_one",
    indicator=True,
    suffixes=("_ref", "_test"),
)
bad = b._merge != "both"
print("Missing or extra trials:", bad.sum())
for c in v:
    x, y = [b[c + s] for s in ["_ref", "_test"]]
    miss = (b._merge == "both") & ~np.isclose(
        x, y, equal_nan=True, rtol=0, atol=a.tolerance_ms if c.endswith("_ms") else 0
    )
    print(c, "mismatched", miss.sum())
    bad = bad | miss
print("Total rows:", len(b), "failed:", bad.sum())
if bad.any():
    b.loc[bad].to_csv("solver_differences.csv", index=False)
    sys.exit(1)
