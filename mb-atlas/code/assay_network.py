"""Reconstruct the neural comparisons of A01-A03 and A07-A08 from the public edges.
This does not model colour learning, the conditioning process, or a fly's decision."""

from experiment import *

root = p.parent
d = root / "data/network"
atlas = pd.read_csv(root / "data/atlas/crosswalk380.csv").query("common")


def worker(i):
    side = sides[i]
    n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
    O = n[n.group == "target"]
    K = n[~n.group.isin(["source", "target"])]
    e = pd.read_csv(d / (side + "_edges.csv.gz"))
    rows = []
    probe = []
    hit = []
    for src_id, src in enumerate(core):
        pn = n[(n.group == "source") & (n.type == src)]
        for cut in ([5, 10] if src in ("DM1_lPN", "DM2_lPN") else [5]):
            g = e[e.w >= cut]
            ss = g[g.pre.isin(pn.index)]
            k = K[K.index.isin(ss.post)]
            oo = g[g.pre.isin(k.index)]
            ro = pd.concat([pn, k, O])
            Z = pd.concat([ss, oo])
            A, B = len(pn), len(k)
            ek = arr(
                np.column_stack(
                    [ro.index.get_indexer(Z.pre), ro.index.get_indexer(Z.post)]
                )
            )
            base = np.ascontiguousarray(Z.w, float)
            mask = arr(
                ro.type.eq("KCg-d").astype(int)
                + 2 * ro.type.str.startswith("KCa'b'").astype(int)
            )
            targets = atlas[atlas.input == src]
            modality = targets.modality.iloc[0]
            post = O.type.isin(targets.output).to_numpy()
            if cut == 5:
                hit.extend([[side, modality, t] for t in k.index])
            for hz in [25, 50, 100, 150, 200]:
                start, events = stim(28411 + 100 * i + src_id, A, hz, 0.1, 30)

                def simulate(block, gain, w):
                    x = np.zeros((30, len(ro), 3))
                    calc(
                        len(ro),
                        A,
                        B,
                        len(ek),
                        ek,
                        w,
                        30,
                        start,
                        events,
                        mask,
                        block,
                        0.1,
                        20,
                        5,
                        0.275 * gain,
                        1.8,
                        7,
                        2.2,
                        x,
                    )
                    return x[:, A + B :, 0].sum(axis=0)

                if cut == 5:
                    for gain in [0.5, 1, 2]:
                        for block, name in enumerate(["intact", "D", "AP"]):
                            y = simulate(block, gain, base)
                            rows.append(
                                [
                                    side,
                                    src,
                                    modality,
                                    hz,
                                    gain,
                                    name,
                                    int(y[post].sum()),
                                ]
                            )
                if src in ("DM1_lPN", "DM2_lPN") and hz in [50, 100, 150]:
                    for factor in [1, 0.75, 0.5, 0.25, 0]:
                        w = base.copy()
                        dm1 = g[g.pre.isin(n[n.type == "DM1_lPN"].index)].post
                        affected = Z.post.isin(
                            O[O.type == "MBON11"].index
                        ) & Z.pre.isin(dm1)
                        w[affected] *= factor
                        y = simulate(0, 1, w)
                        for t in (
                            ["MBON11", "MBON14", "MBON18"]
                            if factor == 1
                            else ["MBON11"]
                        ):
                            probe.append(
                                [
                                    side,
                                    src,
                                    cut,
                                    hz,
                                    factor,
                                    t,
                                    y[O.type.eq(t).to_numpy()].sum() / 30,
                                ]
                            )
    hits = pd.DataFrame(hit, columns=["side", "mod", "id"])
    sens = []
    for lab, modality in [("Light", "visual"), ("Odour", "olfactory")]:
        for sub, w in [
            ("dorsal gamma", K.type.eq("KCg-d")),
            ("alpha/beta", K.type.str.startswith("KCab")),
        ]:
            t = K[w]
            sens.append(
                [
                    side,
                    lab,
                    sub,
                    len(t),
                    sum(t.index.isin(hits[hits["mod"] == modality].id)),
                ]
            )
    return rows, probe, sens


if __name__ == "__main__":
    with mp.Pool(5) as pool:
        res = pool.map(worker, range(5))

    def combine(i, header):
        return pd.DataFrame(
            [z for item in res for z in item[i]], columns=header.split()
        )

    a = combine(0, "side input modality hz gain arm spikes")
    a.to_csv(r / "A01_A02_spikes.csv", index=False)
    m = a.groupby(["side", "hz", "gain", "modality", "arm"]).spikes.sum().unstack()
    old = pd.read_csv(root / "data/assays/modalities.csv").query(
        "case=='reference' and measure=='spikes'"
    )
    for code in ["D", "AP"]:
        v = (1 - m[code] / m.intact.replace(0, np.nan)).unstack().reset_index()
        q = old[old.block == code].merge(v, on=["side", "hz", "gain"], validate="1:1")
        assert len(q) == 75
        for k, l in [
            ("visual_x", "visual_y"),
            ("odour", "olfactory"),
            ("thermal_x", "thermal_y"),
        ]:
            np.testing.assert_allclose(q[k], q[l], equal_nan=True, atol=1e-9, rtol=1e-8)
            print(
                code,
                k,
                "rows",
                len(q),
                "mismatches",
                sum(~np.isclose(q[k], q[l], equal_nan=True)),
            )
    b = combine(1, "side input cut hz gain output spikes")
    c = combine(2, "side stimulus subtype n hits")
    for df, name, vals in [
        (b, "odours", ["spikes"]),
        (c, "channel_support", ["n", "hits"]),
    ]:
        old = pd.read_csv(root / "data/assays" / (name + ".csv"))
        t = old.merge(df, on=[k for k in df if k not in vals], validate="1:1")
        assert len(old) == len(t) == len(df)
        print(name, len(old), len(t))
        for k in vals:
            mismatch = t[~np.isclose(t[k + "_x"], t[k + "_y"])]
            assert mismatch.empty, mismatch.head()
            print(k, "verified", len(t), "values")
        df.to_csv(r / ("rerun_" + name + ".csv"), index=False)
