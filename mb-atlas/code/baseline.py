"""Can an anatomy-only linear tally reproduce the rank changes in the spiking simulation?
Reference is model output, not biological data. Use fixed masks, no fitted coefficients.
"""

from experiment import *
from confirm import select


def lead(w):
    return w.idxmax() if w.sum() > 0 and (w == w.max()).sum() == 1 else ""


def tv(a, b):
    return (
        0.5 * abs(a / a.sum() - b / b.sum()).sum()
        if min(a.sum(), b.sum()) > 0
        else np.nan
    )


def compare():
    cells = pd.read_csv(r / "cell_activity.csv.gz")
    rep = pd.read_csv(r / "repeat90_targets.csv.gz")
    check = []
    for side in sides:
        d = p.parent / "data/network"
        n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
        O = n[n.group == "target"]
        g = pd.read_csv(d / (side + "_edges.csv.gz"))
        g = g[g.post.isin(O.index)].copy()
        g["typ"] = O.type.loc[g.post].values
        for src in inputs[:-1]:
            rel = rep[(rep.input == src) & (rep.side == side)].set_index("output")
            ix = cells[(cells.input == src) & (cells.side == side)].set_index("kc")
            zz = select[
                (select.pct == 10) & (select.input == src) & (select.side == side)
            ]
            con = g[g.pre.isin(ix.index) & g.typ.isin(rel.index)].copy()
            con["linear"] = con.w * ix.input_sum.loc[con.pre].values
            con["kc_spikes"] = con.w * ix.spikes.loc[con.pre].values
            con["count"] = 1
            allres = {}
            for name in ["intact", "input", "product"]:
                omit = (
                    []
                    if name == "intact"
                    else [int(k) for k in zz[zz.method == name].iloc[0].cells.split()]
                )
                raw = con[~con.pre.isin(omit)]
                sums = (
                    raw.groupby("typ")[["linear", "kc_spikes"]]
                    .sum()
                    .reindex(rel.index, fill_value=0)
                )
                sums["relays"] = (
                    raw.groupby("typ").pre.nunique().reindex(rel.index, fill_value=0)
                )
                sums["simulation"] = rel[name if name == "intact" else name + "_spikes"]
                allres[name] = sums
            for meth in sums:
                x, y, z = [a[meth] for a in allres.values()]
                a, b, c = [lead(v) for v in [x, y, z]]
                check.append([side, src, meth, a, b, c, tv(x, y), tv(x, z)])
    q = pd.DataFrame(
        check, columns="side input method leader postI postP tvI tvP".split()
    )
    q.to_csv(r / "static.csv", index=False)
    ref = q[q.method == "simulation"].set_index(["side", "input"])
    valid = ref[(ref.leader != "") & (ref.postI != "") & (ref.postP != "")]
    assert len(valid) == 151
    out = []
    for name, a in q.groupby("method"):
        a = a.set_index(["side", "input"]).loc[valid.index]
        for mode in ["I", "P"]:
            c = "post" + mode
            y = valid.leader != valid[c]
            m = (a.leader != "") & (a[c] != "")
            h = m & (a.leader != a[c])
            out.append(
                [
                    name,
                    mode,
                    len(y),
                    int(m.sum()),
                    int((a.leader == valid.leader).sum()),
                    int((a[c] == valid[c]).sum()),
                    int(y.sum()),
                    int(h.sum()),
                    int((y & h).sum()),
                    int(
                        (y & h & (a.leader == valid.leader) & (a[c] == valid[c])).sum()
                    ),
                ]
            )
    b = pd.DataFrame(
        out,
        columns="method block n unique baseline_match post_match observed_sw predicted_sw matched_sw exact_transition".split(),
    )
    b.to_csv(r / "static_summary.csv", index=False)
    print(b.to_string(index=False))
    print(q[(q.side == "ML") & (q.input == "DP1m_adPN")])


if __name__ == "__main__":
    compare()
