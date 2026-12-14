"""Numerical audit, gain stress test, alternate contact export, aMe26 and gamma-s1 specificity."""

from experiment import *

lib2 = Path(tmp.name) / "clock.so"
subprocess.run(
    [
        "g++",
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c++17",
        str(p / "clock.cpp"),
        "-o",
        str(lib2),
    ],
    check=True,
)
clock = ct.CDLL(str(lib2)).clockref
clock.argtypes = [I, I, I, iv, dv, I, iv, iv, dv]
clock.restype = None


def sweep(i):
    side = sides[i]
    d = p.parent / "data/network"
    n = pd.read_csv(d / (side + "_cells.csv.gz")).set_index("id")
    OUT = n[n.group == "target"]
    KC = n[~n.group.isin(["source", "target"])]
    checks = []
    states = []
    probe = []
    replay = []
    for alt in range(2 if i < 2 else 1):
        e = pd.read_csv(d / (side + ("_alternate" if alt else "_edges") + ".csv.gz"))
        for si, src in enumerate(inputs):
            if src == "aMe26" and i == 4:
                continue
            srcs = n[(n.type == src) & (n.group == "source")]
            ss = e[e.pre.isin(srcs.index)]
            aa = KC[KC.index.isin(ss.post)]
            oo = e[e.pre.isin(aa.index)]
            ro = pd.concat([srcs, aa, OUT])
            A, B = len(srcs), len(aa)
            z = pd.concat([ss, oo])
            ek = arr(
                np.column_stack(
                    [ro.index.get_indexer(z.pre), ro.index.get_indexer(z.post)]
                )
            )
            wt = np.ascontiguousarray(z.w, float)
            stimseed = 28411 + 100 * i + si if src in core else 340000 + i * 100 + si
            start, events = stim(stimseed, A, 100, 0.1, 30)
            targets = list(T[T.input == src].output) if src != "aMe26" else ["MBON07"]

            def run(gain, subset=[]):
                a = np.zeros((30, len(ro), 3))
                mask = arr(ro.type.isin(subset))
                calc(
                    len(ro),
                    A,
                    B,
                    len(ek),
                    ek,
                    wt,
                    30,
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
                return a

            for gain in ([1] if alt else [0.5, 1, 2]):
                a = run(gain)
                if (
                    not alt
                    and gain == 1
                    and src in ["DC1_adPN", "VP3+_vPN", "aMe12", "aMe26", "VM5d_adPN"]
                ):
                    nc = 5
                    b = np.zeros((nc, len(ro), 2))
                    clock(len(ro), A, len(ek), ek, wt, nc, start, events, b)
                    w = b[:, A:] - a[:nc, A:, :2]
                    for label, x in [("KC", w[:, :B]), ("MBON", w[:, B:])]:
                        checks.append(
                            [
                                side,
                                src,
                                label,
                                nc,
                                x.shape[1],
                                x.size // 2,
                                (x[:, :, 0] != 0).sum(),
                                (abs(x[:, :, 1]) > 0.0001).sum(),
                                abs(x[:, :, 1]).max(),
                            ]
                        )
                for target in targets:
                    sel = ro.type.eq(target).values
                    cnt = a[:, sel, 0].sum(axis=1)
                    states.append(
                        [
                            side,
                            src,
                            target,
                            alt,
                            gain,
                            int(sum(cnt > 0)),
                            int(cnt.sum()),
                            oo[oo.post.isin(ro.index[sel])].pre.nunique(),
                        ]
                    )
                if src in ["aMe26", "aMe12"]:
                    for lbl, sub in (
                        [("all", []), ("posterior", ["KCab-p"])]
                        if src == "aMe26"
                        else [
                            ("all", []),
                            ("dorsal", ["KCg-d"]),
                            ("dorsal+s1", ["KCg-d", "KCg-s1"]),
                            ("s1", ["KCg-s1"]),
                        ]
                    ):
                        m = run(gain, sub) if sub else a
                        for target in targets:
                            y = (
                                m[:, ro.type.eq(target).values, 0]
                                .sum(axis=1)
                                .astype(int)
                            )
                            probe.append(
                                [side, src, target, alt, gain, lbl, sum(y), sum(y > 0)]
                            )
                            if gain == 1 and not alt and src == "aMe12":
                                replay.extend(
                                    [[side, target, lbl, j, v] for j, v in enumerate(y)]
                                )
    print("finished", side, flush=True)
    return states, checks, probe, replay


if __name__ == "__main__":
    with mp.Pool(5) as pool:
        o = pool.map(sweep, range(5))
    for j, (name, c) in enumerate(
        [
            ("gain", "side input output alt gain trials spikes relays"),
            (
                "numerics",
                "side input class trials cells comparisons count_errors first_errors max_ms",
            ),
            ("branches", "side input output alt gain block spikes trials"),
            ("replay", "side target block trial spikes"),
        ]
    ):
        tab = pd.DataFrame([v for l in o for v in l[j]], columns=c.split())
        tab.to_csv(r / (name + ".csv"), index=False)
        if j == 1:
            print(tab.sum(numeric_only=True))
        if j == 3:
            ref = pd.read_csv(p.parent / "data/atlas/visual_trial_subset.csv.gz").query(
                "case=='reference' and gain==1 and hz==100"
            )
            tab.block = tab.block.map(
                dict(all="intact", dorsal="D", s1="S1") | {"dorsal+s1": "both"}
            )
            rr = tab.merge(ref, on=["side", "target", "block", "trial"], validate="1:1")
            assert len(rr) == 3600 and (rr.spikes_x == rr.spikes_y).all()
            print(
                "legacy comparisons",
                len(rr),
                "disagreements",
                (rr.spikes_x != rr.spikes_y).sum(),
            )
