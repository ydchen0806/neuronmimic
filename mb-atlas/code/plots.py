"""Vector plates 5 and 8 from the public repeat, stimulus, and audit tables."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Rectangle

base = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--fresh", action="store_true", help="read freshly simulated tables"
)
fresh = parser.parse_args().fresh
dest = base / "results"
data = dest if fresh else base / "reference"
out = dest / "figures"
out.mkdir(parents=True, exist_ok=True)
K = "#1A1A1A"
C = "#82B7D6"
W = "#F29E73"
G = "#72BCAB"
U = "#BEA7D8"
Y = "#F2CE79"
N = "#C9D4DA"
sides = ["FL", "FR", "ML", "MR", "HR"]
five = [C, W, G, U, Y]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.linewidth": 0.55,
        "axes.labelpad": 2,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "text.color": K,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read(n):
    return pd.read_csv(data / n)


H = 565
B = 510


def chart(x, y, w, h):
    return fig.add_axes([x / B, 1 - (y + h) / H, w / B, h / H])


def label(x, y, t, sz=7, weight=False, center=False):
    fig.text(
        x / B,
        1 - y / H,
        t,
        ha="center" if center else "left",
        va="top",
        fontsize=sz,
        fontweight="bold" if weight else "normal",
    )


def panel(x, y, i, t):
    label(x, y, i, 9.3, True)
    label(x + 12, y + 0.7, t, 7.9, True)


def band(x, y, t, c):
    fig.add_artist(
        Rectangle(
            (x / B, 1 - (y + 6.4) / H),
            8 / B,
            5 / H,
            fc=c,
            ec=K,
            lw=0.48,
            transform=fig.transFigure,
        )
    )
    label(x + 11, y, t)


def box(a):
    for spine in a.spines.values():
        spine.set_visible(True)


def dot(a, x, y, c, s=14):
    a.scatter(x, y, color=c, s=s, edgecolor=K, linewidth=0.46, zorder=3, clip_on=False)


def save(n):
    fig.savefig(
        out / f"Fig{n}.pdf",
        metadata={"CreationDate": None, "Title": f"Mushroom body atlas, Fig. {n}"},
    )
    plt.close(fig)


def bar(a, x, y, w, c):
    return a.bar(x, y, w, color=c, edgecolor=K, lw=0.5)


def grid(a, df, colour, log=False, labels=None):
    t = df.to_numpy()
    vals = np.log1p(t) if log else t
    a.imshow(
        vals,
        cmap=LinearSegmentedColormap.from_list("pearl", ["#FBFBFC", colour]),
        aspect="auto",
        vmin=0,
    )
    for (i, j), n in np.ndenumerate(t):
        a.text(
            j,
            i,
            str(int(n)) if n or not log else "·",
            ha="center",
            va="center",
            fontsize=6.7,
            weight="bold" if n >= 15 else "normal",
        )
    a.set_xticks(np.arange(len(df.columns)), df.columns)
    a.set_yticks(np.arange(len(df)), labels if labels is not None else df.index)
    a.tick_params(length=0, pad=3)
    for i in np.arange(len(df) - 1) + 0.5:
        a.axhline(i, color="white", lw=0.65)
    for i in np.arange(len(df.columns) - 1) + 0.5:
        a.axvline(i, color="white", lw=0.65)
    box(a)


def activity():
    global fig
    fig = plt.figure(figsize=(B / 72, H / 72))
    panel(2, 1, "a", "Recruitment on all five sides")
    z = read("pair_summary.csv")
    u = read("atlas811.csv.gz")
    a = chart(45, 30, 114, 79)
    for j, (val, c) in enumerate([(1, C), (15, G)]):
        y = np.arange(3)[::-1] + 0.18 - j * 0.36
        x = [len(z), sum(z.min_kc_trials >= val), sum(z.min_trials >= val)]
        a.barh(y, x, height=0.34, color=c, edgecolor=K, lw=0.5)
        for k, v in zip(y, x):
            a.text(v + 18, k, str(v), fontsize=6.5, va="center")
    band(45, 16, "≥1 trial", C)
    band(99, 16, "≥15 trials", G)
    a.set(
        ylim=(-0.55, 2.55),
        yticks=[2, 1, 0],
        yticklabels=["Path", "KC", "MBON"],
        xlim=(0, 1010),
        xticks=[0, 400, 800],
        xlabel="Input–output pairs",
    )
    panel(173, 1, "b", "Sensitivity to drive")
    w = read("response.csv").query(
        "panel=='all' and scope=='All' and model=='standard'"
    )
    a = chart(203, 30, 117, 79)
    for j, (f, c) in enumerate(zip(["any", "half", "reliable", "every"], [C, G, Y, U])):
        band(184 + j * 38, 16, ["≥1", "≥15", "≥24", "30"][j], c)
        n = np.arange(3) + (j - 1.5) * 0.205
        b = bar(a, n, w[f], 0.189, c)
        for k, v in zip(n, w[f]):
            a.text(k, v + 1.5, str(v), fontsize=5.9, ha="center", va="bottom")
    a.set(
        xticks=range(3),
        xticklabels=w.hz,
        ylim=(0, 121),
        yticks=[0, 50, 100],
        xlabel="Input frequency (Hz)",
        ylabel="Pairs",
    )
    panel(335, 1, "c", "Recruitment by hemisphere")
    a = chart(367, 30, 139, 79)
    for j, (val, c) in enumerate([(1, C), (15, G)]):
        v = u.trials_target.ge(val).groupby(u.side).sum().reindex(sides)
        b = bar(a, np.arange(5) + 0.18 * (2 * j - 1), v, 0.35, c)
        a.bar_label(b, fontsize=6.0, padding=1.4)
    a.set(
        ylim=(0, 606),
        ylabel="Pairs with output",
        xticks=range(5),
        xticklabels=sides,
        yticks=[0, 200, 400, 600],
        xlabel="Hemisphere",
    )
    band(364, 16, "≥1 trial", C)
    band(430, 16, "≥15 trials", G)
    panel(2, 147, "d", "Pairs with at least 15 responses on every side")
    v = z[z.min_trials >= 15]
    v = u.pivot(index=["input", "output"], columns="side", values="trials_target").loc[
        list(zip(v.input, v.output)), sides
    ]
    a = chart(84, 174, 143, 151)
    grid(
        a,
        v,
        G,
        labels=[x.split("_")[0] + " → " + y.replace("MBON", "") for x, y in v.index],
    )
    a.xaxis.tick_top()
    label(4, 161, "PN → MBON", 6.9, True)
    panel(244, 147, "e", "DP1m to MBON07 in right FlyWire")
    band(274, 164, "First relay spike", C)
    band(375, 164, "First target spike", W)
    v = (
        (read("trial_times.csv.gz") if fresh else read("timing.csv"))
        .query("side=='FR' and input=='DP1m_adPN' and output=='MBON07'")
        .sort_values("first_kc_ms")
    )
    a = chart(275, 182, 227, 126)
    for j, t in enumerate(v.itertuples()):
        if pd.notna(t.first_output_ms):
            a.plot([t.first_kc_ms, t.first_output_ms], [j + 1] * 2, lw=0.55, color=K)
            dot(a, t.first_output_ms, j + 1, W, 8)
        dot(a, t.first_kc_ms, j + 1, C, 8)
    a.set(
        xlim=(0, 1000),
        yticks=[1, 10, 20, 30],
        ylim=(0.1, 31),
        xlabel="Time from stimulus onset (ms)",
        ylabel="Trial, ordered by first KC spike",
    )
    panel(2, 349, "f", "Groups outside the initial screen")
    g = (
        read("audit198.csv")
        .query("original==0")
        .sort_values(["shared", "group"], ascending=[False, True])
    )
    g = g.set_index("group")[
        ["N", "shared", "expanded_fired", "expanded_fired_on_route"]
    ]
    g.columns = ["All", "Path", "Fired", "Both"]
    a = chart(44, 380, 105, 110)
    grid(a, g, C, True)
    a.xaxis.tick_top()
    label(12, 499, "Counts of distinct KCs per group", 6.7)
    panel(167, 349, "g", "aMe26 to MBON07")
    b = (
        read("route_activity.csv.gz" if fresh else "aMe26.csv")
        .query("input=='aMe26' and hz==150")
        .set_index("side")
        .loc[sides[:4]]
    )
    band(186, 366, "KC", C)
    band(239, 366, "MBON", W)
    a = chart(196, 386, 110, 99)
    for j, (col, c) in enumerate([("trials_kc", C), ("trials_target", W)]):
        bc = bar(a, np.arange(4) + 0.17 * (j * 2 - 1), b[col], 0.32, c)
        a.bar_label(bc, fontsize=6.5, padding=1)
    a.set(
        ylim=(0, 30),
        ylabel="Trials with spikes",
        xticks=range(4),
        xticklabels=sides[:4],
        xlabel="Hemisphere",
    )
    panel(324, 349, "h", "Time from first relay to output")
    a = chart(366, 383, 136, 103)
    for j, side in enumerate(sides):
        q = u.loc[u.side == side, "delay_ms"].dropna()
        l, mid, h = q.quantile([0.25, 0.5, 0.75])
        v = a.violinplot([q], [j], widths=0.8, vert=False, showextrema=False)["bodies"][
            0
        ]
        v.set_facecolor(five[j])
        v.set_alpha(1)
        v.set_edgecolor(K)
        v.set_linewidth(0.5)
        a.plot([l, h], [j, j], color=K, lw=1.5)
        dot(a, mid, j, "white", 9)
    a.set(
        xlim=(0, 1000),
        yticks=range(5),
        yticklabels=sides,
        xticks=[0, 250, 500, 750, 1000],
        xlabel="Paired delay (ms)",
    )
    a.invert_yaxis()
    label(347, 366, "Responsive pairs per hemisphere", 6.9)
    label(5, 535, "FL / FR    FlyWire, left / right", 7.1, True)
    label(170, 535, "ML / MR    maleCNS, left / right", 7.1, True)
    label(351, 535, "HR    Hemibrain, right", 7.1, True)
    save(5)


def perturb():
    global fig
    fig = plt.figure(figsize=(B / 72, H / 72))
    m = read("matched.csv").set_index("condition")
    panel(2, 1, "a", "Pooled spike loss")
    x = (
        read("effects.csv")
        .query("hz==100 and pct==10")
        .set_index("method")
        .loc[["product", "input", "output", "subtype", "random"]]
    )
    a = chart(57, 24, 98, 83)
    v = a.barh(
        range(5), 100 * x.loss, height=0.67, color=[W, C, U, Y, N], edgecolor=K, lw=0.55
    )
    a.bar_label(v, fmt="%.1f", padding=2, fontsize=6.6)
    a.set(
        xlim=(0, 86),
        xticks=[0, 20, 40, 60, 80],
        yticks=range(5),
        yticklabels=["Product", "Input", "Output", "Subtype", "Random"],
        xlabel="Spikes lost (%)",
    )
    panel(170, 1, "b", "Change in output shares")
    a = chart(201, 29, 110, 78)
    band(202, 15, "Input", C)
    band(253, 15, "Product", W)
    for j, (col, c) in enumerate([("tv_I", C), ("tv_P", W)]):
        b = bar(
            a,
            np.arange(2) + 0.19 * (2 * j - 1),
            m.loc[["ref100", "same"], col],
            0.36,
            c,
        )
        a.bar_label(b, fmt="%.3f", padding=1.4, fontsize=6.3)
    a.set(
        ylim=(0, 0.27),
        yticks=[0, 0.1, 0.2],
        xticks=range(2),
        xticklabels=["30 (150)", "90 (163)"],
        xlabel="Trials (profiles)",
        ylabel="Mean TV distance",
    )
    panel(332, 1, "c", "DP1m in left maleCNS")
    a = chart(362, 29, 142, 78)
    band(338, 15, "Intact", N)
    band(390, 15, "Input", C)
    band(438, 15, "Product", W)
    t = (
        read("repeat90_targets.csv.gz")
        .query("side=='ML' and input=='DP1m_adPN'")
        .nlargest(5, "intact")
    )
    for j, (col, c) in enumerate(
        zip(["intact", "input_spikes", "product_spikes"], [N, C, W])
    ):
        bar(a, np.arange(5) + 0.244 * (j - 1), t[col] / 90, 0.23, c)
    a.set(
        ylim=(0, 50),
        xticks=range(5),
        xticklabels=t.output.str[4:],
        xlabel="MBON type",
        ylabel="Spikes per trial",
    )
    panel(2, 145, "d", "Matched profiles")
    a = chart(36, 177, 114, 102)
    z = pd.read_csv(dest / "new90.csv").query("responsive")
    a.plot([0, 1], [0, 1], ls="--", color=K, lw=0.54)
    for i, side in enumerate(sides):
        q = z[z.side == side]
        dot(a, q.tvI, q.tvP, five[i], 12)
        band(2 + 32 * i, 161, side, five[i])
    a.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="TV after input block",
        ylabel="TV after product block",
    )
    panel(167, 145, "e", "Sensitivity to block and model")
    a = chart(231, 177, 94, 102)
    q = m.loc[
        [
            "5 percent",
            "same",
            "20 percent",
            "all outputs",
            "double gain",
            "alternate",
            "additional",
        ]
    ]
    n = np.arange(len(q))
    a.hlines(n, q.tv_I, q.tv_P, colors=K, lw=0.7)
    dot(a, q.tv_I, n, C, 19)
    dot(a, q.tv_P, n, W, 19)
    a.set(
        xlim=(0, 0.38),
        xticks=[0, 0.1, 0.2, 0.3],
        yticks=n,
        yticklabels=[
            "5% block",
            "10% block",
            "20% block",
            "35 outputs",
            "Double gain",
            "Alt. export",
            "Extra inputs",
        ],
        xlabel="Mean TV distance",
    )
    a.invert_yaxis()
    band(200, 161, "Input", C)
    band(260, 161, "Product", W)
    panel(341, 145, "f", "Similar loss of total spikes")
    label(355, 161, "97 profiles within 5 percentage points", 6.85)
    a = chart(375, 177, 129, 102)
    z = z[(z.NI - z.NP).abs() / z.NB <= 0.05]
    d = (z.tvP - z.tvI).sort_values()
    a.bar(
        np.arange(1, len(d) + 1),
        d,
        width=0.95,
        color=np.where(d >= 0, W, C),
        linewidth=0,
    )
    a.axhline(0, lw=0.55, c=K)
    a.set(
        xlim=(0, 98),
        ylim=(-0.24, 0.8),
        xticks=[1, 25, 50, 75, 97],
        yticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8],
        xlabel="Ranked profiles",
        ylabel="TV difference (P − I)",
    )
    a = chart(46, 341, 130, 77)
    x = pd.read_csv(dest / "new90.csv").query("gap>0")
    assert len(x) == 151
    for j, (c, v) in enumerate([(C, "I"), (W, "P")]):
        panel(
            2 + 180 * j,
            313,
            "gh"[j],
            ("Input" if j == 0 else "Product") + " block, 90 trials",
        )
        if j:
            a = chart(222, 341, 130, 77)
        z = pd.crosstab(x.B, x[v])
        z = z.reindex(columns=sorted(set(x.I) | set(x.P)), fill_value=0)
        z.columns = z.columns.str[4:]
        z.index = z.index.str[4:]
        grid(a, z, c, True)
        a.set_ylabel("Intact leader")
        a.set_xlabel("Leader after block")
    panel(367, 313, "i", "Minimum lead and switches")
    b = pd.read_csv(dest / "margins.csv").query("trials==90 and margin<=0.1")
    a = chart(397, 341, 107, 77)
    for j, (col, c) in enumerate(zip(["switches_I", "switches_P"], [C, W])):
        a.plot(range(len(b)), b[col], color=K, lw=0.65, zorder=1)
        dot(a, np.arange(len(b)), b[col], c, 15)
    a.set(
        xticks=range(6),
        xticklabels=["0", "0.5", "1", "2", "5", "10"],
        ylim=(0, 53),
        yticks=[0, 20, 40],
        xlabel="Minimum gap (pp)",
        ylabel="Switches",
    )
    band(386, 328, "Input", C)
    band(438, 328, "Product", W)
    panel(2, 457, "j", "Exact transitions across two stimulus sets")
    a = chart(61, 484, 221, 58)
    b = pd.read_csv(dest / "repeatability.csv")
    leg = ["30 trials", "90 trials", "Both sets", "Same change"]
    for j, (col, c) in enumerate(
        zip(
            ["first_switch", "repeat_switch", "both_switch", "same_transition"],
            [N, U, G, Y],
        )
    ):
        band(45 + j * 60, 472, leg[j], c)
        t = a.barh(
            np.arange(2) + 0.195 * (1.5 - j),
            b[col],
            height=0.175,
            color=c,
            edgecolor=K,
            lw=0.45,
        )
        a.bar_label(t, padding=1.8, fontsize=6.5)
    a.set(
        yticks=range(2),
        yticklabels=["Input", "Product"],
        xlim=(0, 45),
        xticks=[0, 10, 20, 30, 40],
    )
    a.invert_yaxis()
    panel(309, 457, "k", "Dependence on input identity")
    q = pd.read_csv(dest / "input_means.csv").sort_values("difference")
    label(328, 472, "Mean TV difference in 49 input types", 7)
    a = chart(346, 488, 155, 53)
    a.bar(
        np.arange(1, len(q) + 1),
        q.difference,
        width=0.84,
        color=np.where(q.difference >= 0, W, C),
        edgecolor=K,
        lw=0.27,
    )
    a.axhline(0, lw=0.55, c=K)
    a.set(xticks=[1, 12, 24, 36, 49], xlim=(0, 50), ylabel="P − I")
    save(8)


if __name__ == "__main__":
    activity()
    perturb()
