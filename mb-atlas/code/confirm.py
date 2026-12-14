"""Sensitivity check on disjoint trains. Frozen selections from the reference table.
This is a computational replication using the same animals, not new validation animals.
"""

from experiment import *

select = pd.read_csv(r / "deletion_masks.csv.gz")
select = select[select.method.isin(["product", "input"]) & (select.input != "aMe26")]


def rep(i):
    side = sides[i]
    d = p.parent / "data/network"
    n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
    O = n[n.group == "target"]
    K = n[~n.group.isin(["source", "target"])]
    ctl = []
    demo = []
    for alt in range(1 + (i < 2)):
        g = pd.read_csv(d / (side + ("_alternate" if alt else "_edges") + ".csv.gz"))
        for j, src in enumerate(inputs[:-1]):
            srcs = n[(n.type == src) & (n.group == "source")]
            ss = g[g.pre.isin(srcs.index)]
            aa = K[K.index.isin(ss.post)]
            oo = g[g.pre.isin(aa.index)]
            ro = pd.concat([srcs, aa, O])
            A, B = len(srcs), len(aa)
            z = pd.concat([ss, oo])
            ek = arr(
                np.column_stack(
                    [ro.index.get_indexer(z.pre), ro.index.get_indexer(z.post)]
                )
            )
            wt = np.ascontiguousarray(z.w, float)
            seed = 480000 + 100 * i + j
            nt = 90
            start, events = stim(seed, A, 100, 0.1, nt)
            sub = select[(select.side == side) & (select.input == src)]

            def run(ids, gain=1):
                a = np.zeros((nt, len(ro), 3))
                mask = arr(ro.index.isin(ids))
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
                b = a[:, A + B :, 0].sum(axis=0).astype("int64")
                return pd.Series(b, index=O.type).groupby(level=0).sum()

            srcpairs = T[T.input == src].output
            for gain in ([1] if alt else [1, 2]):
                raw = run([], gain)
                for pct in ([10] if (alt or gain == 2) else [5, 10, 20]):
                    v = sub[sub.pct == pct]
                    assert len(v) == 2
                    d1 = {
                        z.method: run([int(x) for x in z.cells.split()], gain)
                        for z in v.itertuples()
                    }
                    for scope, ix in [("shared", srcpairs), ("all35", raw.index)]:
                        y = [t.reindex(ix) for t in (raw, d1["input"], d1["product"])]
                        a, b, c = [q.sum() for q in y]
                        valid = min(a, b, c) > 0
                        unique = valid and all(sum(h == h.max()) == 1 for h in y)
                        tops = [t.idxmax() if unique else "" for t in y]
                        ds = [
                            abs(y[0] / a - h / h.sum()).sum() / 2 if valid else np.nan
                            for h in y[1:]
                        ]
                        ctl.append(
                            [src, side, seed, alt, gain, pct, scope, a, b, c]
                            + ds
                            + [unique]
                            + tops
                        )
                    if gain == 1 and pct == 10 and not alt:
                        for name in srcpairs:
                            demo.append(
                                [
                                    src,
                                    side,
                                    name,
                                    raw[name],
                                    d1["input"][name],
                                    d1["product"][name],
                                ]
                            )
    print("done", side, flush=True)
    return ctl, demo


if __name__ == "__main__":
    with mp.Pool(5) as pool:
        res = pool.map(rep, range(5))
    q = pd.DataFrame(
        sum([v[0] for v in res], []),
        columns="input side seed alt gain pct scope intact input_spikes product_spikes input_tv product_tv unique top0 topI topP".split(),
    )
    q.to_csv(r / "repeat90.csv.gz", index=False)
    pd.DataFrame(
        sum([v[1] for v in res], []),
        columns="input side output intact input_spikes product_spikes".split(),
    ).to_csv(r / "repeat90_targets.csv.gz", index=False)
