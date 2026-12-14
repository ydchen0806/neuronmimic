"""Aggregate trial and intervention data. All rates give output spikes summed across cells per one-second trial."""

from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import ttest_ind

p = Path(__file__).resolve().parent
f = p.parent
r = p.parent / "results"


def read(n):
    return pd.read_csv(r / (n + ".csv.gz"))


def save(t, n):
    t.to_csv(r / (n + ".csv"), index=False, float_format="%.8g")


def lab(v):
    return np.select(
        [v.side.str.startswith(j) for j in "FMH"], list("FMH"), default="-"
    )


base = ["input", "output", "side"]
S = ["FL", "FR", "ML", "MR", "HR"]
cart = pd.read_csv(f / "data/atlas/crosswalk380.csv")
core = cart[cart.common][["input", "output", "modality"]]
all8 = set(core.input)


def main():
    A = read("route_activity")
    A = A[A.input != "aMe26"].copy()
    A["panel"] = np.where(A.input.isin(all8), "core", "additional")
    B = A[A.hz == 100].copy()
    assert len(B) == 4055 and len(B[B.panel == "core"]) == 570
    G = read("group_activity")
    G = G[(G.input != "aMe26") & (G.side != "HR")]
    full = pd.read_csv(f / "data/atlas/pairs7000.csv.gz")
    full = full[full.recurrent]
    for side in S:
        assert all(
            B[B.side == side].set_index(base[:2]).relays.sort_index()
            == full.set_index(base[:2])[side].sort_index()
        )
    V = pd.read_csv(r / "gain.csv")
    V = V[V.input != "aMe26"]
    Y = V[(V.alt == 0) & (V.gain == 1)].merge(B, on=base)
    assert ((Y.spikes_x == Y.spikes_y) & (Y.trials == Y.trials_target)).all()
    M = V[(V.alt == 1) | (V.side.isin(["ML", "MR", "HR"]) & (V.gain == 1))]
    rows = []
    for hz in [50, 100, 150]:
        for k, j in [
            ("standard", A[A.hz == hz]),
            ("half", V[V.gain == 0.5]),
            ("double", V[V.gain == 2]),
            ("alternate", M),
        ]:
            if k != "standard" and hz != 100:
                continue
            v = j.rename(columns={"trials": "trials_target"})
            for panel, df in [
                ("all", v),
                ("core", v[v.input.isin(all8)]),
                ("added", v[~v.input.isin(all8)]),
            ]:
                for scope, sd in [("All", S), ("F", S[:2]), ("M", S[2:4])] + [
                    (u, [u]) for u in S
                ]:
                    x = df[df.side.isin(sd)].groupby(base[:2])
                    y = x.trials_target.min()
                    rows.append(
                        [
                            panel,
                            k,
                            hz,
                            scope,
                            len(y),
                            sum(x.relays.min() > 0),
                            sum(y > 0),
                            sum(y >= 15),
                            sum(y >= 24),
                            sum(y == 30),
                        ]
                    )
    summary = pd.DataFrame(
        rows,
        columns="panel model hz scope tested connected any half reliable every".split(),
    )
    save(summary, "response")
    print(
        summary[
            (summary.panel == "all")
            & (
                (summary.scope == "All")
                | ((summary.model == "standard") & (summary.hz == 100))
            )
        ].to_string(index=False)
    )
    rows = []
    for mode, U in [("core", G[G.input.isin(all8)]), ("extended", G)]:
        for side, u in U.groupby("side"):
            z = u.groupby(base).size()
            rows.append(
                [
                    mode,
                    side,
                    len(u),
                    u.group.nunique(),
                    z.median(),
                    z.min(),
                    z.max(),
                    (u.active > 0).sum(),
                    u.loc[u.active > 0, "group"].nunique(),
                    u.loc[u.trials >= 15, "group"].nunique(),
                ]
            )
    gg = pd.DataFrame(
        rows,
        columns="panel side memberships groups median min max firing_memberships firing_groups half_groups".split(),
    )
    save(gg, "reuse")
    print(gg.to_string(index=False))
    H = G.merge(core, on=["input", "output"])
    m = H.groupby(["group", "modality"]).size().unstack(fill_value=0)
    m["classes"] = (m > 0).sum(axis=1)
    m["member_pairs"] = m.iloc[:, :3].sum(axis=1)
    save(m.reset_index(), "modality_groups")
    J = (
        H.groupby(["modality", "side"])
        .agg(
            memberships=("group", "size"),
            groups=("group", "nunique"),
            pairs=("output", "size"),
        )
        .reset_index()
    )
    for a in J.itertuples():
        z = H[(H.modality == a.modality) & (H.side == a.side)].groupby(base).size()
        J.loc[a.Index, ["pairs", "min", "median", "max"]] = [
            len(z),
            z.min(),
            z.median(),
            z.max(),
        ]
    save(J, "modalities")
    b = B.merge(core, on=base[:2], how="left")
    b["panel"] = np.where(b.input.isin(all8), "core", "added")
    c = G.groupby(base).agg(
        groups=("group", lambda g: " ".join(sorted(g))), n_groups=("group", "size")
    )
    y = (
        G[G.active > 0]
        .groupby(base)
        .agg(
            firing_groups=("group", lambda g: " ".join(sorted(g))),
            n_firing=("group", "size"),
        )
    )
    b = b.merge(c, on=base, how="left").merge(y, on=base, how="left")
    for col in ["n_groups", "n_firing"]:
        b[col] = b[col].fillna(0).astype(int)
    b.loc[b.side == "HR", ["n_groups", "n_firing"]] = np.nan
    b["direction"] = "PN>KC>MBON"
    b["spikes_per_trial"] = b.spikes / 30
    b["cutoff"] = 5
    b["trials"] = 30
    b["responded_half"] = b.trials_target >= 15
    b["five_side_min_trials"] = b.groupby(base[:2]).trials_target.transform("min")
    b.to_csv(r / "atlas811.csv.gz", index=False)
    save(b[b.panel == "core"], "atlas114")
    u = (
        B.groupby(base[:2])
        .agg(
            min_trials=("trials_target", "min"),
            max_trials=("trials_target", "max"),
            min_kc_trials=("trials_kc", "min"),
            spikes=("spikes", "sum"),
            relays=("relays", "sum"),
        )
        .reset_index()
    )
    save(u.sort_values("min_trials", ascending=False), "pair_summary")
    print(
        "half across five",
        u[u.min_trials >= 15].input.value_counts().to_dict(),
        "KC",
        sum(u.min_kc_trials >= 15),
        "KC any",
        sum(u.min_kc_trials > 0),
    )
    print("KC delay", B.delay_ms.median(), B.target_ms.median(), B.kc_ms.median())
    k = read("cell_activity")
    k = k[k.side != "HR"]
    ref = pd.read_csv(f / "data/atlas/by_frozen_group.csv").rename(
        columns={"frozen_group": "group"}
    )
    for col, tab in [
        ("core", k[k.input.isin(all8)]),
        ("expanded", k[k.input != "aMe26"]),
        ("aMe26", k[k.input == "aMe26"]),
    ]:
        for tx, sel in [
            ("input", tab),
            ("fired", tab[tab.spikes > 0]),
            ("fired_on_route", tab[(tab.spikes > 0) & (tab.in_pool == 1)]),
        ]:
            ref[col + "_" + tx] = (
                ref.group.map(sel.groupby("group").kc.nunique()).fillna(0).astype(int)
            )
    h = pd.read_csv(f / "data/atlas/all_cells.csv.gz").rename(
        columns={"frozen_group": "group"}
    )
    for name, sel in [
        ("max_input", h.groupby("group").max_inputs.max()),
        ("max_output", h.groupby("group").max_outputs.max()),
    ]:
        ref[name] = ref.group.map(sel)
    ref["native_type"] = ref.group.map(h.groupby("group").native_type.first())
    save(ref, "audit198")
    print(
        ref[ref.original == 0][
            [
                "group",
                "N",
                "shared",
                "core_input",
                "core_fired",
                "expanded_fired",
                "expanded_fired_on_route",
                "aMe26_fired",
                "max_input",
                "max_output",
            ]
        ].to_string(index=False)
    )
    # Paired interventions, comparing an identical number of cells in each input and side.
    w = (
        read("perturbations")
        .query("input!='aMe26'")
        .merge(
            A[base + ["hz", "spikes", "trials_target", "relays"]],
            on=base + ["hz"],
            suffixes=("_after", "_before"),
            validate="m:1",
        )
    )
    key = ["hz", "pct", "method", "rep", "input", "side"]
    w["abs_diff"] = abs(w.spikes_after - w.spikes_before)
    w["responding_before"] = (w.trials_target >= 15).astype(int)
    w["lost"] = (w.responding_before.eq(1) & (w.responding < 15)).astype(int)
    w["preserved"] = (w.responding_before.eq(1) & (w.responding >= 15)).astype(int)
    w["gained"] = (w.responding_before.eq(0) & (w.responding >= 15)).astype(int)
    w["within10"] = (
        (w.spikes_before > 0) & (w.abs_diff <= 0.1 * w.spikes_before)
    ).astype(int)
    w["active"] = (w.spikes_before > 0).astype(int)
    for v in ["after", "before"]:
        w[v] = w["spikes_" + v] / w.groupby(key)["spikes_" + v].transform("sum")
        w["top_" + v] = (
            w["spikes_" + v]
            .eq(w.groupby(key)["spikes_" + v].transform("max"))
            .astype(int)
        )
    w["distance"] = (w.after - w.before).abs() / 2
    w["same"] = w.top_after * w.top_before
    z = (
        w.groupby(key)[
            [
                "spikes_before",
                "spikes_after",
                "distance",
                "top_before",
                "top_after",
                "same",
                "responding_before",
                "preserved",
                "lost",
                "gained",
                "active",
                "within10",
            ]
        ]
        .sum()
        .reset_index()
    )
    z["loss"] = 1 - z.spikes_after / z.spikes_before.replace(0, np.nan)
    z.loc[z.spikes_after == 0, "distance"] = np.nan
    z["unique"] = (
        (z.top_before == 1)
        & (z.top_after == 1)
        & (z.spikes_after > 0)
        & (z.spikes_before > 0)
    )
    z["swap"] = z.unique & (z.same == 0)
    z["silent"] = (z.spikes_before > 0) & (z.spikes_after == 0)
    z.to_csv(r / "by_input_perturb.csv.gz", index=False)

    def calc(a):
        m = (
            a.groupby(["hz", "pct", "method", "rep"])
            .agg(
                spikes_before=("spikes_before", "sum"),
                spikes_after=("spikes_after", "sum"),
                tv=("distance", "mean"),
                mean_loss=("loss", "mean"),
                n_profiles=("distance", "count"),
                pre=("responding_before", "sum"),
                lost=("lost", "sum"),
                still=("preserved", "sum"),
                gain=("gained", "sum"),
                unique=("unique", "sum"),
                swaps=("swap", "sum"),
                n_active=("active", "sum"),
                within10=("within10", "sum"),
                silent=("silent", "sum"),
            )
            .reset_index()
        )
        m["loss"] = 1 - m.spikes_after / m.spikes_before
        m["lost_fraction"] = m.lost / m.pre
        m["switch_fraction"] = m.swaps / m.unique
        return m

    rep = calc(z)
    save(rep, "effect_per_mask")
    q = rep.drop(columns="rep").groupby(["hz", "pct", "method"]).mean().reset_index()
    save(q, "effects")
    tab = q.query("hz==100 and pct==10")
    print(
        tab[
            [
                "method",
                "loss",
                "mean_loss",
                "pre",
                "lost",
                "gain",
                "unique",
                "swaps",
                "tv",
                "silent",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    regs = []
    for l, u0 in z.groupby("side"):
        j = calc(u0)
        j["side"] = l
        regs.append(j)
    save(pd.concat(regs), "effect_by_side")
    T = (
        w.query("hz==100 and pct==10")
        .groupby(base + ["method"])
        .agg(
            before=("spikes_before", "mean"),
            after=("spikes_after", "mean"),
            miss=("lost", "mean"),
            responding=("responding", "mean"),
            trials_pre=("trials_target", "mean"),
        )
        .reset_index()
    )
    T.to_csv(r / "effect_by_target.csv.gz", index=False)
    # Exclude one input at a time and never infer independent animals from masks.
    P = (
        z.query("hz==100 and pct==10")
        .groupby(["input", "method"])[
            ["spikes_before", "spikes_after", "lost", "responding_before"]
        ]
        .mean()
    )
    R = P.groupby(level=1).transform("sum") - P
    R["loss"] = 1 - R.spikes_after / R.spikes_before
    save(R.reset_index(), "without_input")
    print(
        "loo gap range",
        (R.loss.unstack()["product"] - R.loss.unstack()["random"])
        .agg(["min", "max"])
        .to_list(),
    )


if __name__ == "__main__":
    main()
