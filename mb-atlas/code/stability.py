"""Descriptive tests for near ties, stimulus repetitions and the choice of denominator."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
dest = root / "results"
dest.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument(
    "--fresh",
    action="store_true",
    help="read recomputed profiles instead of the reference tables",
)
source = dest if ap.parse_args().fresh else root / "reference"
key = ["side", "input"]


def scores(d):
    out = []
    for (side, src), a in d.groupby(key):
        z = {"input": src, "side": side}
        for lab, col in zip("BIP", ["intact", "input_spikes", "product_spikes"]):
            x = a.set_index("output")[col].sort_values(ascending=False)
            total = x.sum()
            gap = (
                (x.iloc[0] - (x.iloc[1] if len(x) > 1 else 0)) / total if total else 0.0
            )
            z[lab] = x.index[0] if gap > 0 else ""
            z["N" + lab] = int(total)
            z["gap" + lab] = gap
            if lab == "B":
                base = x / x.sum()
            else:
                z["tv" + lab] = (
                    0.5 * (base - x / total).abs().sum()
                    if min(total, z["NB"]) > 0
                    else np.nan
                )
                z["switch" + lab] = bool(z["B"] and z[lab] and z[lab] != z["B"])
        z["gap"] = min(z["gap" + lab] for lab in "BIP")
        z["responsive"] = min(z["N" + lab] for lab in "BIP") > 0
        out.append(z)
    return pd.DataFrame(out)


def run():
    orig = pd.read_csv(source / "effect_by_target.csv.gz")
    orig["method"] = orig.method + "_spikes"
    t = (
        orig.pivot(index=key + ["output", "before"], columns="method", values="after")
        .reset_index()
        .rename(columns={"before": "intact"})
    )
    q = pd.read_csv(source / "repeat90_targets.csv.gz")
    assert len(t) == len(q) == 4055
    x, y = scores(t), scores(q)
    assert len(x) == len(y) == 275
    x.to_csv(dest / "first30.csv", index=False)
    y.to_csv(dest / "new90.csv", index=False)

    def counts(d):
        return [
            len(d),
            d.switchI.sum(),
            d.switchP.sum(),
            (d.switchP & ~d.switchI).sum(),
            (d.switchI & ~d.switchP).sum(),
        ]

    allrows = []
    for lab, b in [(30, x), (90, y)]:
        z = b[b.responsive]
        for margin in [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2]:
            v = z[(z.gap >= margin) & (z.gap > 0)]
            allrows.append([lab, margin] + counts(v))
        assert counts(z[z.gap > 0])[:3] == (
            [136, 22, 38] if lab == 30 else [151, 24, 47]
        )
    ms = pd.DataFrame(
        allrows,
        columns="trials margin denominator switches_I switches_P P_only I_only".split(),
    )
    print(ms.to_string(index=False))
    ms.to_csv(dest / "margins.csv", index=False)
    both = x[x.gap > 0].merge(
        y[y.gap > 0], on=key, suffixes=("30", "90"), validate="1:1"
    )
    records = []
    for lab in "IP":
        a, b = both["switch" + lab + "30"], both["switch" + lab + "90"]
        same = (both.B30 == both.B90) & (both[lab + "30"] == both[lab + "90"])
        records.append(
            [
                lab,
                len(both),
                a.sum(),
                b.sum(),
                (a & b).sum(),
                (a & b & same).sum(),
                (a == b).sum(),
                (both.B30 == both.B90).sum(),
            ]
        )
    z = pd.DataFrame(
        records,
        columns="arm n first_switch repeat_switch both_switch same_transition same_status same_intact_leader".split(),
    )
    print(z.to_string(index=False))
    z.to_csv(dest / "repeatability.csv", index=False)
    # Include silent responses as a separate state, not an imputed winning cell.
    rows = []
    for t, d in [(30, x), (90, y)]:
        for k in "IP":
            rows.append(
                [
                    t,
                    k,
                    (d.NB == 0).sum(),
                    ((d.NB > 0) & (d["N" + k] == 0)).sum(),
                    ((d.NB == 0) & (d["N" + k] > 0)).sum(),
                    d.responsive.sum(),
                    (d.gap > 0).sum(),
                ]
            )
    a = pd.DataFrame(
        rows,
        columns="trials arm silent_intact newly_silent newly_active responsive_all unique_all".split(),
    )
    print(a.to_string(index=False))
    a.to_csv(dest / "silent.csv", index=False)
    val = y[y.responsive].copy()
    val["diff"] = val.tvP - val.tvI
    val["loss_gap"] = (val.NI - val.NP).abs() / val.NB
    match = val[val.loss_gap <= 0.05]
    print(
        "median TV change",
        val["diff"].median(),
        "matched",
        match.tvI.mean(),
        match.tvP.mean(),
        counts(match[match.gap > 0]),
    )
    val.groupby("input").agg(
        n=("side", "size"), difference=("diff", "mean")
    ).reset_index().to_csv(dest / "input_means.csv", index=False)


if __name__ == "__main__":
    run()
