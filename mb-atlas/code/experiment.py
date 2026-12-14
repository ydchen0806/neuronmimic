"""Run type stimulation and paired, equal-size deletion experiments on archived directed cell-to-cell data."""

import os

for z in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[z] = "1"
from engine import *
from collections import defaultdict
import pandas as pd, itertools, multiprocessing as mp

r = p.parent / "results"
r.mkdir(exist_ok=True)
t = pd.read_csv(p.parent / "data/atlas/pairs7000.csv.gz")
T = t[t.recurrent]
sides = ["FL", "FR", "ML", "MR", "HR"]
core = [
    "DC1_adPN",
    "DM1_lPN",
    "DM2_lPN",
    "DP1l_adPN",
    "DP1m_adPN",
    "aMe12",
    "aMe20",
    "VP3+_vPN",
]
inputs = core + sorted(set(T.input) - set(core)) + ["aMe26"]


def one(i):
    side = sides[i]
    d = p.parent / "data/network"
    n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
    e = pd.read_csv(d / (side + "_edges.csv.gz"))
    OUT = n[n.group == "target"]
    KC = n[~n.group.isin(["source", "target"])]
    edgesK = e[e.post.isin(OUT.index)]
    nt = 30
    paths = []
    idx = []
    summary = []
    trials = []
    groups = []
    cells = []
    masks = []
    tim = []
    details = []
    single = []
    for si, src in enumerate(inputs):
        if src == "aMe26" and side == "HR":
            continue
        srcs = n[(n.type == src) & (n.group == "source")]
        p0 = T[T.input == src]
        targets = list(p0.output) if src != "aMe26" else ["MBON07"]
        ss = e[e.pre.isin(srcs.index)]
        aa = KC[KC.index.isin(ss.post)]
        oo = edgesK[edgesK.pre.isin(aa.index)]
        ro = pd.concat([srcs, aa, OUT])
        A, B = len(srcs), len(aa)
        assert A and B
        z = pd.concat([ss, oo])
        froms = ro.index.get_indexer(z.pre)
        tos = ro.index.get_indexer(z.post)
        ek = arr(np.column_stack([froms, tos]))
        wt = np.ascontiguousarray(z.w, float)
        assert ek.min() >= 0
        by = OUT.type.to_numpy()
        indeg = ss.groupby("post").w.sum().reindex(aa.index).to_numpy()
        outdeg = oo.groupby("pre").w.sum().reindex(aa.index, fill_value=0).to_numpy()
        Y = oo[oo.post.isin(OUT.index[OUT.type.isin(targets)])]
        ids = np.flatnonzero(aa.index.isin(Y.pre))
        assert len(ids) > 0
        stimseed = 28411 + 100 * i + si if src in core else 340000 + i * 100 + si
        meta = []
        outputdata = []
        for typ in targets:
            tgt = np.where(by == typ)[0] + A + B
            ed = oo[oo.post.isin(ro.index[tgt])]
            u = np.where(aa.index.isin(ed.pre))[0]
            if src != "aMe26":
                assert len(u) == p0.loc[p0.output == typ, side].iloc[0], (
                    src,
                    side,
                    typ,
                )
            meta.append((typ, tgt, u))
            outputdata.append(tgt)

        def run(cut, hz=100):
            start, events = ST[hz]
            mask = np.zeros(len(ro), np.int32)
            mask[cut + A] = 1
            a = np.zeros((nt, len(ro), 3))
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
                0.275,
                1.8,
                7,
                2.2,
                a,
            )
            mat = np.array([a[:, tgt, 0].sum(1) for tgt in outputdata], int)
            return mat, a

        ST = {hz: stim(stimseed, A, hz, 0.1, nt) for hz in [50, 100, 150]}

        def time(a, ix):
            q = np.where(a[:, ix, 0] > 0, a[:, ix, 1], np.inf).min(1)
            return q

        def med(q):
            return (
                round(float(np.median(q[np.isfinite(q)])), 3)
                if np.any(np.isfinite(q))
                else ""
            )

        for hz in [50, 100, 150]:
            mat, a = run(np.array([], int), hz)
            if hz == 100:
                base = mat.copy()
                b0 = a.copy()
                for j, (k, row) in enumerate(aa.iterrows()):
                    cnt = a[:, A + j, 0]
                    cells.append(
                        [
                            src,
                            side,
                            k,
                            row["group"],
                            row["type"],
                            int(indeg[j]),
                            int(outdeg[j]),
                            int(j in ids),
                            int(cnt.sum()),
                            int(sum(cnt > 0)),
                            med(time(a, [A + j])),
                        ]
                    )
                st, events = ST[100]
                inp = defaultdict(list)
                for k, df in ss.groupby("post"):
                    inp[k] = ",".join(
                        str(x) + "@" + str(v) for x, v in zip(df.pre, df.w)
                    )
                for j, tg in enumerate(OUT.index):
                    cnt = a[:, A + B + j, 0]
                    if by[j] in targets:
                        details.append(
                            [
                                src,
                                side,
                                by[j],
                                tg,
                                int(cnt.sum()),
                                int(sum(cnt > 0)),
                                med(time(a, [A + B + j])),
                            ]
                        )
            for z0, (typ, target, u) in enumerate(meta):
                cnt = mat[z0]
                firstK = time(a, u + A)
                firstT = time(a, target)
                assert np.all(
                    firstK[np.isfinite(firstT)] + 1.8
                    <= firstT[np.isfinite(firstT)] + 1e-7
                )
                keep = np.isfinite(firstT)
                segment = a[:, u + A, 0]
                active = (segment > 0).any(axis=0)
                fired = int(keep.sum())
                q = aa.iloc[u]
                g = q.group
                summary.append(
                    [
                        src,
                        typ,
                        side,
                        hz,
                        stimseed,
                        A,
                        len(u),
                        len(target),
                        int(active.sum()),
                        int((segment.sum(1) > 0).sum()),
                        fired,
                        int(cnt.sum()),
                        med(firstK),
                        med(firstT),
                        med((firstT[keep] - firstK[keep])),
                    ]
                )
                if hz != 100:
                    continue
                for k in range(nt):
                    tim.append(
                        [
                            src,
                            typ,
                            side,
                            k,
                            int(segment[k].sum()),
                            round(firstK[k], 1) if np.isfinite(firstK[k]) else "",
                            int(cnt[k]),
                            round(firstT[k], 1) if keep[k] else "",
                        ]
                    )
                locs = oo[oo.post.isin(ro.index[target])].groupby("pre")
                for k, v in locs:
                    paths.append(
                        [
                            src,
                            side,
                            typ,
                            k,
                            inp[k],
                            ",".join(
                                str(x) + "@" + str(y) for x, y in zip(v.post, v.w)
                            ),
                        ]
                    )
                for gid, ii in g.groupby(g).indices.items():
                    gr = u[ii]
                    fc = time(a, A + gr)
                    groups.append(
                        [
                            src,
                            typ,
                            side,
                            gid,
                            len(gr),
                            int(active[ii].sum()),
                            int(np.isfinite(fc).sum()),
                            med(fc),
                        ]
                    )
        rng = np.random.default_rng(84000 + i * 100 + si)
        labels = aa.type.to_numpy()
        rep = 20
        priorities = {"input": indeg, "output": outdeg, "product": indeg * outdeg}
        order = {
            s: ids[np.lexsort((rng.random(len(ids)), -v[ids]))]
            for s, v in priorities.items()
        }
        random = [rng.permutation(ids) for b in range(rep)]
        subgroups = {s: ids[labels[ids] == s] for s in sorted(set(labels[ids]))}

        def control(chosen):
            return np.concatenate(
                [
                    rng.choice(xx, size=sum(labels[chosen] == s), replace=False)
                    for s, xx in subgroups.items()
                ]
            )

        for pct in [5, 10, 20]:
            ncut = int(np.ceil(len(ids) * pct / 100))
            strategies = [(s, 0, v[:ncut]) for s, v in order.items()]
            if pct == 10:
                strategies += [("random", j, x[:ncut]) for j, x in enumerate(random)]
                strategies += [
                    ("subtype", j, control(order["product"][:ncut])) for j in range(rep)
                ]
            else:
                strategies += [
                    ("random", j, x[:ncut]) for j, x in enumerate(random[:5])
                ]
            for method, rep0, cut in strategies:
                assert len(np.unique(cut)) == ncut
                for hz in (
                    [100, 50, 150]
                    if pct == 10
                    and ((method in priorities) or (method == "random" and rep0 < 5))
                    else [100]
                ):
                    mat, _ = run(cut, hz)
                    if hz == 100:
                        masks.append(
                            [
                                src,
                                side,
                                pct,
                                method,
                                rep0,
                                len(ids),
                                ncut,
                                " ".join(str(k) for k in aa.index[cut]),
                            ]
                        )
                    for j, typ in enumerate(targets):
                        trials.append(
                            [
                                src,
                                side,
                                typ,
                                hz,
                                pct,
                                method,
                                rep0,
                                int(mat[j].sum()),
                                int((mat[j] > 0).sum()),
                                int((mat[j] < base[j]).sum()) if hz == 100 else "",
                                int((mat[j] > base[j]).sum()) if hz == 100 else "",
                            ]
                        )
        if src in ("aMe12", "aMe26"):
            for label in (
                ["dorsal", "s1", "both"]
                if src == "aMe12"
                else ["posterior", "outside_posterior"]
            ):
                chosen = {
                    "dorsal": ["KCg-d"],
                    "s1": ["KCg-s1"],
                    "both": ["KCg-d", "KCg-s1"],
                    "posterior": ["KCab-p"],
                    "outside_posterior": ["KCab-p"],
                }[label]
                ix = aa.type.isin(chosen).values
                if label == "outside_posterior":
                    ix = ~ix
                for hz in [50, 100, 150]:
                    m, _ = run(np.flatnonzero(ix), hz)
                    for j, typ in enumerate(targets):
                        single.append(
                            [
                                src,
                                side,
                                typ,
                                hz,
                                label,
                                int(m[j].sum()),
                                int((m[j] > 0).sum()),
                            ]
                        )
        if si % 10 == 0:
            print(side, si, src, "n", len(ids), flush=True)
    for name, rows, cols in [
        (
            "cell_activity",
            cells,
            "input side kc group native_type input_sum output_sum in_pool spikes trials first_ms",
        ),
        ("output_cells", details, "input side output cell spikes trials first_ms"),
        (
            "route_activity",
            summary,
            "input output side hz seed sources relays targets active_relays trials_kc trials_target spikes kc_ms target_ms delay_ms",
        ),
        (
            "group_activity",
            groups,
            "input output side group members active trials first_ms",
        ),
        (
            "trial_times",
            tim,
            "input output side trial kc_spikes first_kc_ms target_spikes first_output_ms",
        ),
        (
            "contacts",
            paths,
            "input side output kc sources_at_contacts targets_at_contacts",
        ),
        ("deletion_masks", masks, "input side pct method rep pool removed cells"),
        (
            "perturbations",
            trials,
            "input side output hz pct method rep spikes responding trials_down trials_up",
        ),
        ("branch_controls", single, "input side output hz block spikes responding"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            r / (name + "_" + side + ".csv.gz"), index=False
        )
    return side


if __name__ == "__main__":
    with mp.Pool(5) as pool:
        print(pool.map(one, range(5)))
    for f in r.glob("*_FL.csv.gz"):
        tag = f.name[:-10]
        df = pd.concat(
            [
                pd.read_csv(
                    r / (tag + "_" + s + ".csv.gz"), dtype=str, keep_default_na=False
                )
                for s in sides
            ]
        )
        df.to_csv(r / (tag + ".csv.gz"), index=False)
        print(tag, len(df))
        for s in sides:
            (r / (tag + "_" + s + ".csv.gz")).unlink()
