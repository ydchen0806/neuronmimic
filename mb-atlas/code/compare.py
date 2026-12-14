from analyse import *


def summarize(v, tag, ds):
    u = v.dropna(subset=["input_tv", "product_tv"])
    y = u[u.unique].copy()
    b = y.top0 != y.topI
    c = y.top0 != y.topP
    ds.append(
        [
            tag,
            len(v),
            len(u),
            len(y),
            1 - v.input_spikes.sum() / v.intact.sum(),
            1 - v.product_spikes.sum() / v.intact.sum(),
            u.input_tv.mean(),
            u.product_tv.mean(),
            b.sum(),
            c.sum(),
            sum(~b & c),
            sum(b & ~c),
            sum(u.product_tv > u.input_tv),
            sum(u.product_tv < u.input_tv),
        ]
    )


def make():
    d = read("repeat90")
    a = read("by_input_perturb")
    a = a[(a.pct == 10) & (a.method.isin(["input", "product"]))]
    rows = []
    joint = []
    checks = []
    for hz, x in a.groupby("hz"):
        z = x.pivot(index=["side", "input"], columns="method")
        s = z.spikes_before.input
        t = pd.DataFrame(
            dict(
                intact=s,
                input_spikes=z.spikes_after.input,
                product_spikes=z.spikes_after["product"],
                input_tv=z.distance.input,
                product_tv=z.distance["product"],
                unique=z.unique.all(axis=1),
                top0=False,
                topI=z["swap"].input,
                topP=z["swap"]["product"],
            )
        ).reset_index()
        summarize(t, "ref" + str(hz), rows)
        if hz == 100:
            for i, u in t.groupby("side"):
                summarize(u, "reference" + i, rows)
            joint = t.copy()
    ref = d.query('alt==0 and gain==1 and pct==10 and scope=="shared"')
    alt = pd.concat(
        [ref[~ref.side.isin(["FL", "FR"])], d.query('alt==1 and scope=="shared"')]
    )
    for i, v in [
        ("same", ref),
        ("alternate", alt),
        ("all outputs", d.query('alt==0 and gain==1 and pct==10 and scope=="all35"')),
        ("double gain", d.query('gain==2 and scope=="shared"')),
        ("5 percent", d.query('pct==5 and scope=="shared"')),
        ("20 percent", d.query('pct==20 and scope=="shared"')),
        ("original eight", ref[ref.input.isin(all8)]),
        ("additional", ref[~ref.input.isin(all8)]),
    ]:
        summarize(v, i, rows)
    for i, u in ref.groupby("side"):
        summarize(u, "repeat" + i, rows)
    for j in sorted(ref.input.unique()):
        summarize(ref[ref.input != j], j, checks)
    cols = "condition total shared unique loss_I loss_P tv_I tv_P swaps_I swaps_P P_only I_only larger smaller".split()
    q = pd.DataFrame(rows, columns=cols)
    save(q, "matched")
    print(q.round(4).to_string(index=False))
    u = pd.DataFrame(checks, columns=cols)
    save(u, "repeat_leave_one")
    print("range", min(u.tv_P - u.tv_I), max(u.tv_P - u.tv_I))
    match = joint.dropna().merge(ref.dropna(), on=["input", "side"])
    print(
        "within both",
        len(match),
        match[["input_tv_y", "product_tv_y"]].mean().to_list(),
    )
    k = read("repeat90_targets")
    print(
        k[(k.side == "ML") & (k.input == "DP1m_adPN")]
        .sort_values("intact", ascending=False)
        .head(6)
        .to_string(index=False)
    )
    e = read("effect_by_target")
    print(
        e[
            (e.side == "ML")
            & (e.input == "DP1m_adPN")
            & (e.method.isin(["input", "product"]))
        ]
        .sort_values("before", ascending=False)
        .head(8)
        .to_string(index=False)
    )
    w = read("deletion_masks")
    w = w[(w.pct == 10) & (w.method == "product") & (w.input != "aMe26")]
    print(w[["pool", "removed"]].sum(), (w.removed / w.pool).describe())


if __name__ == "__main__":
    make()
