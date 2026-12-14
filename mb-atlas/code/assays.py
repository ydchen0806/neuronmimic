"""Recalculate 15 assay comparisons from deposited tables, without internet access."""

from pathlib import Path
import hashlib, itertools
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, binomtest, ttest_ind
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parents[1]
D = root / "results"
D.mkdir(exist_ok=True)
I = root / "data/assays"
for r in pd.read_csv(I / "sources.csv").itertuples():
    assert (
        hashlib.sha256((I / r.filename).read_bytes()).hexdigest() == r.sha256
    ), r.filename


def read(name):
    return pd.read_csv(I / (name + ".csv"))


rows = []


def add(i, what, value, units, scope):
    rows.append([f"A{i:02d}", what, float(value), units, scope])


# A01/A02. Firing comparisons require nonzero unblocked responses for both modalities.
a = read("modalities").query("case=='reference' and measure=='spikes'")
p = read("population").query("scope=='recurrent' and cutoff==5 and export!='Princeton'")
for i, tag, name, mode in [
    (1, "D", "dorsal_gamma", "visual"),
    (2, "AP", "alpha_prime_beta_prime", "odour"),
]:
    q = a[a.block == tag]
    x = q[q.valid]
    y = p[(p.population == name) & (p.modality == mode)]
    assert len(q) == 75 and len(x) == 50 and len(y) == 5
    z = x.visual - x.odour if i == 1 else x.odour - x.visual
    assert np.allclose(z, x.difference)
    for k, v in {
        "comparable": len(x),
        "excluded": len(q) - len(x),
        "expected_direction": (z > 0).sum(),
        "tie": (z == 0).sum(),
        "opposite": (z < 0).sum(),
    }.items():
        add(i, k, v, "settings", "5 sides of 3 flies x 5 rates x 3 gains")
    for k, v in [("min", y.fraction.min()), ("max", y.fraction.max())]:
        add(i, "relay_loss_" + k, v * 100, "percent", "5 sides, contacts >= 5")
# Sensitivity to support imbalance across sides. Excluded settings have undefined ratios.
matched_sides = []
matched_flies = []
for block, g in a.groupby("block"):
    full = g.pivot(index=["hz", "gain"], columns="side", values="difference") * 100
    common = full.dropna()
    if len(common) != 7:
        raise ValueError("Check nonzero-baseline criterion")
    all_flies = pd.DataFrame(
        {
            "FlyWire": common[["FL", "FR"]].mean(axis=1),
            "maleCNS": common[["ML", "MR"]].mean(axis=1),
            "hemibrain": common.HR,
        }
    )
    matched_sides.append(common.assign(block=block))
    matched_flies.append(all_flies.assign(block=block))
    print(
        block,
        "strictly positive in common settings",
        (common > 0).sum().sum(),
        "/",
        common.size,
        "overall side medians pp",
        common.median().round(4).to_dict(),
        "median of per-fly side means pp",
        all_flies.median().round(4).to_dict(),
    )
pd.concat(matched_sides).reset_index().to_csv(
    D / "shared_settings_sides_pp.csv", index=False
)
pd.concat(matched_flies).reset_index().to_csv(
    D / "shared_settings_flies_pp.csv", index=False
)
q = read("pathway").query(
    "population=='alpha_prime_beta_prime' and export!='Princeton' and modality=='odour'"
)
q = q.pivot(index="route", columns="side", values="after")
assert q.shape == (95, 5) and not q.isna().any().any()
add(
    2,
    "disconnected_on_all_sides",
    q.eq(0).all(axis=1).sum(),
    "routes",
    "95 olfactory routes",
)
q = read("sensory_recordings")
for r in q.itertuples():
    assert (
        r.hits == r.spike + r.excitation
        and r.n == r.hits + r.inhibition_only + r.no_response
    )
    add(
        3,
        r.stimulus + "_" + r.subtype,
        r.hits,
        "excited stimulus-cell pairs",
        str(r.n) + " pairs",
    )
x = (
    read("channel_support")
    .query("channel=='combined' and contacts==5 and export!='Princeton'")
    .pivot(index="side", columns=["stimulus", "subtype"], values="coverage")
)
ok = (x["Light", "dorsal gamma"] > x["Light", "alpha/beta"]) & (
    x["Odour", "dorsal gamma"] < x["Odour", "alpha/beta"]
)
add(3, "both_directions", ok.sum(), "sides", "5 sides, 3 flies")
# A04. Calculate each held-out site RMSE from bins, then average equally over sites.
q = read("apl_sites")
q["se"] = (q.measured - q.predicted) ** 2
x = np.sqrt(q.groupby(["site", "model"]).se.mean()).unstack()
for k in ["Dye", "Graph", "Graph3", "Skeleton"]:
    add(4, k, x[k].mean(), "mean normalized RMSE", "3 held-out sites, 35 bins per site")
x.to_csv(D / "apl_site_errors.csv")
x = read("test_errors")
for k in ["isopotential_frozen", "native_frozen", "template_train"]:
    add(5, k, x[k].mean(), "mean RMSE mV", "4 test cells, 0-230 ms")
add(
    5,
    "better_than_point",
    (x.native_frozen < x.isopotential_frozen).sum(),
    "cells",
    "4 test cells, no individualized gain",
)
x = read("matched").query("prefix==50 and start==50 and method=='gain'")
for k, v in x.groupby("model").rmse.mean().items():
    add(
        5,
        "calibrated_" + k,
        v,
        "mean RMSE mV",
        "4 test cells, held-out sweeps, 50-230 ms",
    )
q = read("tracking_branch_cuts")
for cutoff, g in q.groupby("minimum"):
    assert (g.intact == g.direct + g.serial - g.same_PN_KC_target).all()
    for k in ["intact", "after_MVP2_cut"]:
        add(6, k, g[k].sum(), "KC relays", f"4 sides of 2 flies, contacts >= {cutoff}")
z = (
    read("zhao_replicates")
    .query("panel in ['4A','4B']")
    .groupby(["panel", "odor", "condition"])
    .performance_index.mean()
    .unstack()
)
for (panel, odor), r in z.iterrows():
    add(
        7,
        panel + " " + odor,
        r.block - r.driver,
        "index point difference",
        "group means, block minus driver",
    )
for k, q in (
    read("pairs")
    .query("case=='merged' and A=='DM1_lPN__MBON18' and B=='DM2_lPN__MBON18'")
    .groupby("threshold")
):
    add(
        7,
        "shared_role",
        q.both.sum(),
        "common KC relays",
        f"4 sides of 2 flies, contacts >= {k}",
    )
x = (
    read("odours")
    .query("output=='MBON11'")
    .groupby(["cut", "hz", "input", "gain"])
    .spikes.sum()
    .unstack()
)
x = (1 - x[0.5] / x[1.0]).unstack() * 100
for (cut, hz), r in x.iterrows():
    for k, v in r.items():
        add(
            8,
            k,
            v,
            "percent loss",
            f"5 sides pooled, {hz} Hz, contacts >= {cut}, weights halved",
        )
add(
    8,
    "greater_DM1_loss",
    (x.DM1_lPN > x.DM2_lPN).sum(),
    "settings",
    "3 rates x 2 thresholds",
)
x = read("screen_predictions")
z = read("heldout")
assert (
    len(x) == len(z) == 106 and z.id_group.nunique() == 105 and x.responded.sum() == 14
)
for title, k in [
    ("spike", "signed_hz"),
    ("peak", "signed_peak_tie"),
    ("reserve", "Up"),
    ("published", "model50"),
]:
    add(
        9,
        title,
        average_precision_score(x.responded, x[k]),
        "average precision",
        "retrospective rank, 14/106 positive",
    )
    err = z[title + "_fraction"] - z.measured_fraction
    add(
        9,
        title,
        100 * np.sqrt((err**2).mean()),
        "RMSE pp",
        "hold out stimulation groups for fraction calibration",
    )
    add(
        9,
        title,
        100 * err[z.responded == 1].mean(),
        "mean bias pp",
        "14 responder types",
    )
# A10/A11. Author slopes come from tabulated notebook outputs, not raw joint coordinates.
x = read("slopes").iloc[:, 0].to_numpy()
signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
stat = ttest_1samp(x, 0.0)
ci = stat.confidence_interval()
add(10, "positive_animal_slopes", (x > 0).sum(), "flies", "7 flies")
for k, v in [("mean", x.mean()), ("CI_low", ci.low), ("CI_high", ci.high)]:
    add(10, k, v, "Hz per 10x light intensity", "t interval, 7 flies")
for k, v in [
    ("t_test", stat.pvalue),
    ("sign_test", binomtest(int((x > 0).sum()), len(x)).pvalue),
    ("sign_flip_mean", (abs(signs @ x) >= abs(x.sum()) - 1e-10).mean()),
]:
    add(10, k, v, "two-sided P", "7 flies, exploratory sensitivity")
a = pd.read_csv(I / "motor_draws.csv.gz")
m = a.query("module=='g' and dt==0.001 and variant=='intact' and drive>0").pivot(
    index="draw", columns="drive", values="hz"
)
assert m.shape == (512, 4) and not m.isna().any().any()
d = np.diff(m.to_numpy(), axis=1)
slopes = np.polyfit(np.log10(m.columns.to_numpy()), m.to_numpy().T, 1)[0]
m["slope"] = slopes
m["pattern"] = np.select(
    [(d > 0).all(axis=1), (d >= 0).all(axis=1)],
    ["strict", "tie without reversal"],
    default="at least one decrease",
)
m.to_csv(D / "DNg100_by_draw.csv")
for k, v in m.pattern.value_counts().items():
    add(10, k, v, "draws", "512 draws, E2 frequency over 4 nonzero drive levels")
add(
    10,
    "positive_overall_slope",
    (slopes > 0).sum(),
    "draws",
    "512 draws, E2 vs log10(drive)",
)
g = a.query("module=='g' and dt==0.001 and variant=='cut_feedback' and drive==250")
assert len(g) == 512
add(
    10,
    "with_feedback_removed",
    (g.hz > 0).sum(),
    "rhythmic outputs",
    "512 draws, drive 250",
)
for stim, g in a.query(
    "module=='b' and dt==0.001 and variant=='intact' and drive==65"
).groupby("stim"):
    assert len(g) == 1024
    add(
        11,
        "flexor_input_" + str(stim),
        (g.hz > 0).sum(),
        "rhythmic outputs",
        "1024 draws per input",
    )
g = read("leg")
add(
    11,
    "any_rhythm",
    g.any_motor.sum(),
    "settings with a rhythmic motor output",
    str(len(g)) + " settings, 9 outputs",
)
x = read("mdn_shape")
r = x.loc[x.native_mV.idxmax()]
assert np.allclose(x.native_mV, -x.CRE042_inhibitory_mV)
add(12, "peak_time", r.time_ms, "ms", "assumed positive final edge")
add(12, "peak_voltage", r.native_mV, "mV", "negative trace is algebraic sign reversal")
x = read("weight_control")
x = x[x.primary]
add(
    13,
    "serial_minimum",
    (x.winner_minimum_fraction == "serial").sum(),
    "directions",
    "7 directions across 4 specimens",
)
add(
    13,
    "LAL051_product",
    (x.winner_product_fraction == "LAL051").sum(),
    "directions",
    "7 directions across 4 specimens",
)
for k in ["min", "max"]:
    add(
        13,
        "ratio_" + k,
        x.product_ratio_LAL051_to_serial.agg(k),
        "fold",
        "7 primary directions",
    )
# A14 and A15. Audit precomputed discrimination and matched-pair summaries.
for r in (
    read("worm_stimulation")
    .query("subset=='indirect' and measure=='kappa'")
    .itertuples()
):
    for k in ["auroc", "low", "high"]:
        add(
            14,
            k,
            getattr(r, k),
            "AUROC",
            f"{r.genotype}, {r.hits}/{r.pairs} indirect pairs",
        )
q = read("signals_contrasts")
add(
    15,
    "direct_mean",
    q[q.measure == "direct-neither"].positive_mean.iloc[0],
    "signal correlation",
    "mouse visual cortex, existing analysis subset",
)
z = q[
    (q.weight_ratio == 1.1)
    & (q.distance_bin_um == 50)
    & (q.degree_quintile == False)
    & (q.fixed_cell == "none")
    & (q.measure == "multiple-one")
]
assert len(z) == 2
for r in z.itertuples():
    assert np.isclose(r.value, r.positive_mean - r.negative_mean)
    for k in ["value", "low", "high"]:
        add(
            15,
            k,
            getattr(r, k),
            "correlation difference",
            f"match common neighbours = {r.common_neighbours}, {int(r.comparisons)} dependent comparisons",
        )
y = pd.DataFrame(rows, columns=["case", "measure", "value", "units", "scope"])
assert y["case"].nunique() == 15
y.to_csv(D / "recalculated.csv", index=False)
print(f"{len(y)} table-level checks across 15 tasks. See recalculated.csv")

# Additional behavioral checks use independent reciprocal scores, not fly counts.
# Fig 4, reciprocal performance indices. 1 PI already averages two reciprocal tests.
z = read("zhao_replicates").query("panel in ['4A','4B']").copy()
z["target"] = z.panel.map({"4A": "α2sc", "4B": "α3"})
z["novel_choice_pct"] = 50 + z.performance_index / 2
z.to_csv(D / "avoidance_by_replicate.csv", index=False)
rows = []
for (p, cue), g in z.groupby(["panel", "odor"]):

    def vals(which):
        return g[g.condition == which].performance_index.values

    block = vals("block")
    for ref in ["driver", "effector"]:
        ctl = vals(ref)
        test = ttest_ind(ctl, block, equal_var=False)
        ci = test.confidence_interval()
        rows.append(
            [
                p,
                g.target.iloc[0],
                cue,
                ref,
                len(ctl),
                len(block),
                ctl.mean(),
                block.mean(),
                50 + ctl.mean() / 2,
                50 + block.mean() / 2,
                ctl.mean() - block.mean(),
                ci.low,
                ci.high,
                test.pvalue,
            ]
        )
a = pd.DataFrame(
    rows,
    columns="panel target cue control n_control n_block PI_control PI_block control_pct block_pct loss_PI lower95 upper95 p".split(),
)
for p, g in a.groupby("panel"):
    i = g.p.sort_values().index
    a.loc[i, "holm4"] = np.minimum(
        1, np.maximum.accumulate(a.loc[i, "p"] * np.arange(len(i), 0, -1))
    )

a["loss_pp"] = a.loss_PI / 2
a["low_pp"] = a.lower95 / 2
a["high_pp"] = a.upper95 / 2
a.to_csv(D / "choice.csv", index=False)
z = read("screen_predictions")
y = z.responded.astype(bool)
pr = z.signed_hz > 0
tp, fp, fn, tn = [int(m.sum()) for m in [y & pr, ~y & pr, y & ~pr, ~y & ~pr]]
assert (tp, fp, fn, tn) == (6, 1, 8, 91)
pd.DataFrame(
    [
        [
            tp,
            fp,
            fn,
            tn,
            tp / (tp + fp),
            tp / (tp + fn),
            (tp + tn) / len(y),
            (tn + fp) / len(y),
        ]
    ],
    columns="TP FP FN TN precision recall accuracy negative_baseline".split(),
).to_csv(D / "extension.csv", index=False)
recomputed = pd.read_csv(D / "recalculated.csv")
archived = pd.read_csv(root / "reference/assays102.csv")
pd.testing.assert_frame_equal(
    recomputed, archived, rtol=1e-8, atol=1e-9, check_exact=False
)
assert len(archived) == 102
print(
    "Verified 102 reference values. A07 choice contrasts and A09 confusion counts written separately."
)
# Target ranking is computed before looking at the performance indices.
v = read("odours").query("gain==1 and output in ['MBON14','MBON18']").copy()
v["animal"] = v.side.str[0]
s = v.groupby(["cut", "hz", "animal", "output"]).spikes.mean().unstack()
t = s.groupby(["cut", "hz"]).mean()
t["diff18minus14"] = t.MBON18 - t.MBON14
assert len(t) == 6 and sum(t.diff18minus14 > 0) == 1
t.to_csv(D / "odour_rank.csv")

m = t.reset_index()
# Control comparisons share the same blocked groups and are not replications.
tests = []
fits = []
for ref in ["driver", "effector"]:
    ar = a[a.control == ref]
    targets = ["α2sc", "α3"]
    train = ar.query("cue=='CS+'").set_index("target").loc[targets]
    test = ar.query("cue=='CS-'").set_index("target").loc[targets]
    lab = train.loss_PI.to_numpy()
    true = test.loss_PI.to_numpy()
    for line in m.itertuples():
        s = np.array([line.MBON18, line.MBON14])
        beta = np.dot(lab, s) / np.dot(s, s)
        pred = s * beta
        for j, tgt in enumerate(targets):
            ctl = test.control_pct.iloc[j]
            tests.append(
                [
                    ref,
                    line.cut,
                    line.hz,
                    tgt,
                    s[j],
                    beta,
                    lab[j],
                    true[j],
                    pred[j],
                    ctl,
                    test.block_pct.iloc[j],
                    ctl - pred[j] / 2,
                    abs(pred[j] - true[j]) / 2,
                ]
            )
        fits.append(
            [
                ref,
                line.cut,
                line.hz,
                np.mean(abs(pred - true)),
                np.mean(abs(lab - true)),
                np.mean(abs(lab.mean() - true)),
                np.mean(abs(true)),
            ]
        )
tc = pd.DataFrame(
    tests,
    columns="control cut hz target mean_spikes slope train_loss_PI test_loss_PI predicted_loss_PI control_choice_pct observed_block_choice_pct predicted_block_choice_pct abs_error_pp".split(),
)
mae = pd.DataFrame(
    fits,
    columns="control cut hz firing_MAE_PI carry_forward_MAE_PI common_effect_MAE_PI zero_MAE_PI".split(),
)
print(
    tc.query("control=='driver' and cut==5 and hz==100").round(5).to_string(index=False)
)
print(mae.round(5).to_string(index=False))
assert all(
    (g.firing_MAE_PI < g.carry_forward_MAE_PI).sum() == 1
    for _, g in mae.groupby("control")
)

tc.to_csv(D / "choice_prediction.csv", index=False)
mae.to_csv(D / "choice_errors.csv", index=False)
for stem in ["choice_prediction", "choice_errors"]:
    pd.testing.assert_frame_equal(
        pd.read_csv(D / (stem + ".csv")),
        pd.read_csv(root / "reference" / (stem + ".csv")),
        rtol=1e-8,
        atol=1e-9,
        check_exact=False,
    )
