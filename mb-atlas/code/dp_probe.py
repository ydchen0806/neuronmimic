"""Directly replay a named case at different drive and gains. Masks are identical."""

from confirm import *


def inspect_case():
    side = "ML"
    i = sides.index(side)
    src = "DP1m_adPN"
    j = inputs.index(src)
    d = p.parent / "data/network"
    n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
    O = n[n.group == "target"]
    K = n[~n.group.isin(["source", "target"])]
    g = pd.read_csv(d / (side + "_edges.csv.gz"))
    srcs = n[(n.type == src) & (n.group == "source")]
    ss = g[g.pre.isin(srcs.index)]
    aa = K[K.index.isin(ss.post)]
    oo = g[g.pre.isin(aa.index)]
    ro = pd.concat([srcs, aa, O])
    A, B = len(srcs), len(aa)
    z = pd.concat([ss, oo])
    ek = arr(
        np.column_stack([ro.index.get_indexer(z.pre), ro.index.get_indexer(z.post)])
    )
    wt = np.ascontiguousarray(z.w, float)
    seed = 480000 + 100 * i + j
    nt = 90
    sub = select[(select.side == side) & (select.input == src) & (select.pct == 10)]
    masks = {"intact": set()} | {
        z.method: set(map(int, z.cells.split())) for z in sub.itertuples()
    }
    mI = masks["input"]
    mP = masks["product"]
    print("common", len(mI & mP), "I only", len(mI - mP), "P only", len(mP - mI))
    srcpairs = T[T.input == src].output
    y = (
        pd.read_csv(r / "repeat90_targets.csv.gz")
        .query("side==@side and input==@src")
        .set_index("output")
    )
    records = []
    for hz in [50, 75, 100, 125, 150]:
        start, events = stim(seed, A, hz, 0.1, nt)
        for gain in [0.5, 0.75, 1, 1.25, 1.5, 2]:
            for name, m in masks.items():
                a = np.zeros((nt, len(ro), 3))
                mask = arr(ro.index.isin(m))
                calc(
                    len(ro),
                    A,
                    B,
                    len(ek),
                    ek,
                    wt,
                    nt,
                    start,
                    events,
                    mask,
                    1,
                    0.1,
                    20,
                    5,
                    0.275 * gain,
                    1.8,
                    7,
                    2.2,
                    a,
                )
                Y = (
                    pd.DataFrame(a[:, A + B :, 0].astype(int).T, index=O.type)
                    .groupby(level=0)
                    .sum()
                    .loc[srcpairs]
                )
                if hz == 100 and gain == 1:
                    assert (
                        Y.sum(axis=1)
                        == y.loc[
                            Y.index, name if name == "intact" else name + "_spikes"
                        ]
                    ).all()
                for k, b in [("all", Y.sum(axis=1))] + [
                    (k, Y.iloc[:, 10 * k : 10 * (k + 1)].sum(axis=1)) for k in range(9)
                ]:
                    records.append(
                        [
                            hz,
                            gain,
                            name,
                            k,
                            b.sum(),
                            (
                                b.idxmax()
                                if b.max() > 0 and sum(b == b.max()) == 1
                                else "-"
                            ),
                            b.MBON09,
                            b.MBON14,
                        ]
                        + list(b)
                    )
    u = pd.DataFrame(
        records,
        columns=["hz", "gain", "block", "batch", "total", "leader", "sp09", "sp14"]
        + list(srcpairs),
    )
    u.to_csv(r / "dp_probe.csv", index=False)
    a = u.query("batch=='all'").pivot(
        index=["hz", "gain"], columns="block", values="leader"
    )
    print(a.value_counts())
    print(
        u.query("hz==100 and gain==1 and batch!='all'")
        .groupby("block")
        .leader.value_counts()
    )
    print(a.loc[100])


if __name__ == "__main__":
    inspect_case()
