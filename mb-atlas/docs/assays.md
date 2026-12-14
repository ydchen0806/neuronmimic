# Fifteen comparisons with published experiments

These are comparisons against published experiments in 13 papers. The data include negative results, proxies and aggregate checks. No new animals were tested. There is no pooled replication rate.

Run `python reproduce.py assays` from the mb-atlas directory to compare 102 numerical entries against [the reference table](../reference/assays102.csv). Run `python reproduce.py network` to additionally recompute neural components of A01, A02, A03, A07 and A08. The remaining entries use the provided precomputed data at the levels given below.

[Assay calculations](../code/assays.py) · [Network replay](../code/assay_network.py) · [Case and DOI mapping](../data/assays/index.csv) · [A07 statistics](../reference/choice.csv) · [A07 held-out choice estimates](../reference/choice_prediction.csv) · [A09 counts](../reference/extension.csv)

| ID | Source | Readout | Reproducible scope | Entries |
|---|---|---|---|---:|
| [A01](#a01) | [Vogt 2016](https://doi.org/10.7554/eLife.14009) | Colour learning after dorsal γ block | Compare visual versus odour spike loss. The predicted direction holds in 50 of 50 interpretable settings. No fitted memory index. | 7 |
| [A02](#a02) | [Vogt 2014](https://doi.org/10.7554/eLife.02395) | Odour learning after α′β′ block | Compare odour versus visual loss. Of 50 interpretable settings, 48 agree and two tie. Another 25 have a silent intact modality. | 8 |
| [A03](#a03) | [Vogt 2016](https://doi.org/10.7554/eLife.14009) | Light and odour responses | Count excited stimulus–cell pairs and recompute input coverage for dorsal γ versus αβ. This control is distinct from α′β′. | 5 |
| [A04](#a04) | [Amin 2020](https://doi.org/10.7554/eLife.56954) | APL calcium spread | Recompute normalized error from 35 spatial bins per held-out site. Three site errors are averaged equally. Native morphologies and calcium movies are outside this release. | 4 |
| [A05](#a05) | [Hafez 2023](https://doi.org/10.7554/eLife.77578) | MBON-α3 voltage response | Aggregate errors from four held-out cells. Template and cable errors are close. The cable fit is not run here. | 9 |
| [A06](#a06) | [Sayin 2019](https://doi.org/10.1016/j.neuron.2019.07.028) | MVP2 and odour tracking | Count direct and serial paths left after cutting MVP2. The model has no prediction of tracking speed. | 4 |
| [A07](#a07) | [Zhao 2021](https://doi.org/10.7554/eLife.66499) | Trained versus novel odour at 24 h | Recalculate Welch contrasts and Holm corrections from reciprocal indices. Rebuild generic DM1 and DM2 probes. Fit a common zero-intercept scale to the two CS+ losses, then apply it to CS−. The fit does not learn the task. | 6 |
| [A08](#a08) | [Hige 2015](https://doi.org/10.1016/j.neuron.2015.11.003) | Odour-specific depression | Scale the weights from DM1-recipient KCs to MBON11, retaining this same mask during DM2 drive. This is an imposed change, not an independently learned plasticity rule. | 13 |
| [A09](#a09) | [Shiu 2024](https://doi.org/10.1038/s41586-024-07763-9) | Rostrum extension | Recalculate binary calls and class rankings from 106 class scores. An observed positive means at least one animal responded. A predicted positive requires MN9 firing at 50 Hz. The network is not refit. | 12 |
| [A10](#a10) | [Pugliese 2026](https://doi.org/10.1038/s41586-026-11195-y) | DNg100 and walking frequency | Compare seven fly slopes with 512 reduced-model draws. A positive fitted slope differs from a strictly increasing sequence. The drive is not calibrated to light power. | 12 |
| [A11](#a11) | [Pugliese 2026](https://doi.org/10.1038/s41586-026-11195-y) | DNb08 and persistent rhythms | Count rhythm-positive settings in the reduced circuit. None of 36 settings yielded a sustained motor rhythm. This is a failed reproduction in the reduced model. | 3 |
| [A12](#a12) | [Bidaye 2014](https://doi.org/10.1126/science.1249964) | Backward walking | Summarise candidate MDN voltage under two final-edge signs. The alternative sign is an algebraic reversal. No backward-walking probability is predicted. | 2 |
| [A13](#a13) | [Rayshubskiy 2025](https://doi.org/10.7554/eLife.102230) | Steering routes | Compare the product and minimum-edge scores in seven directions. Their rankings disagree. The model has no turning angle. | 4 |
| [A14](#a14) | [Randi 2023](https://doi.org/10.1038/s41586-023-06683-4) | Worm stimulation | Read the archived AUROC and interval for indirect pairs. Wild type has 453 responders among 10,119 pairs. This checks the reported summary, without reconstructing the pair-level classifier. | 6 |
| [A15](#a15) | [MICrONS 2025](https://doi.org/10.1038/s41586-025-08790-w) | Mouse signal correlation | Verify differences of matched means and read the archived jackknife bounds. Matching common neighbours reduces the contrast. The imaging data are not refit. | 7 |

## A01

[Direct neural pathways convey distinct visual information to Drosophila mushroom bodies](https://doi.org/10.7554/eLife.14009)

Inputs — [modalities.csv](../data/assays/modalities.csv), [population.csv](../data/assays/population.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| comparable | 50 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| excluded | 25 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| expected_direction | 50 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| tie | 0 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| opposite | 0 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| relay_loss_min | 86.85714 | percent | 5 sides, contacts >= 5 |
| relay_loss_max | 96.66667 | percent | 5 sides, contacts >= 5 |

## A02

[Shared mushroom body circuits underlie visual and olfactory memories in Drosophila](https://doi.org/10.7554/eLife.02395)

Inputs — [modalities.csv](../data/assays/modalities.csv), [pathway.csv](../data/assays/pathway.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| comparable | 50 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| excluded | 25 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| expected_direction | 48 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| tie | 2 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| opposite | 0 | settings | 5 sides of 3 flies x 5 rates x 3 gains |
| relay_loss_min | 8.966327 | percent | 5 sides, contacts >= 5 |
| relay_loss_max | 14.90552 | percent | 5 sides, contacts >= 5 |
| disconnected_on_all_sides | 23 | routes | 95 olfactory routes |

## A03

[Direct neural pathways convey distinct visual information to Drosophila mushroom bodies](https://doi.org/10.7554/eLife.14009)

Inputs — [sensory_recordings.csv](../data/assays/sensory_recordings.csv), [channel_support.csv](../data/assays/channel_support.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| Light_dorsal gamma | 14 | excited stimulus-cell pairs | 24 pairs |
| Light_alpha/beta | 0 | excited stimulus-cell pairs | 22 pairs |
| Odour_dorsal gamma | 1 | excited stimulus-cell pairs | 60 pairs |
| Odour_alpha/beta | 23 | excited stimulus-cell pairs | 55 pairs |
| both_directions | 5 | sides | 5 sides, 3 flies |

## A04

[Localized inhibition in the Drosophila mushroom body](https://doi.org/10.7554/eLife.56954)

Inputs — [apl_sites.csv](../data/assays/apl_sites.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| Dye | 0.2662488 | mean normalized RMSE | 3 held-out sites, 35 bins per site |
| Graph | 0.1519422 | mean normalized RMSE | 3 held-out sites, 35 bins per site |
| Graph3 | 0.156959 | mean normalized RMSE | 3 held-out sites, 35 bins per site |
| Skeleton | 0.154687 | mean normalized RMSE | 3 held-out sites, 35 bins per site |

## A05

[The cellular architecture of memory modules in Drosophila supports stochastic input integration](https://doi.org/10.7554/eLife.77578)

Inputs — [test_errors.csv](../data/assays/test_errors.csv), [matched.csv](../data/assays/matched.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| isopotential_frozen | 5.168496 | mean RMSE mV | 4 test cells, 0-230 ms |
| native_frozen | 3.643609 | mean RMSE mV | 4 test cells, 0-230 ms |
| template_train | 3.65805 | mean RMSE mV | 4 test cells, 0-230 ms |
| better_than_point | 3 | cells | 4 test cells, no individualized gain |
| calibrated_Cable | 1.389893 | mean RMSE mV | 4 test cells, held-out sweeps, 50-230 ms |
| calibrated_OtherSix | 1.423671 | mean RMSE mV | 4 test cells, held-out sweeps, 50-230 ms |
| calibrated_RC | 2.209316 | mean RMSE mV | 4 test cells, held-out sweeps, 50-230 ms |
| calibrated_Reference | 1.297355 | mean RMSE mV | 4 test cells, held-out sweeps, 50-230 ms |
| calibrated_TwoRC | 1.316396 | mean RMSE mV | 4 test cells, held-out sweeps, 50-230 ms |

## A06

[A Neural Circuit Arbitrates between Persistence and Withdrawal in Hungry Drosophila](https://doi.org/10.1016/j.neuron.2019.07.028)

Inputs — [tracking_branch_cuts.csv](../data/assays/tracking_branch_cuts.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| intact | 1095 | KC relays | 4 sides of 2 flies, contacts >= 5 |
| after_MVP2_cut | 752 | KC relays | 4 sides of 2 flies, contacts >= 5 |
| intact | 448 | KC relays | 4 sides of 2 flies, contacts >= 10 |
| after_MVP2_cut | 231 | KC relays | 4 sides of 2 flies, contacts >= 10 |

## A07

[Differential conditioning produces merged long-term memory in Drosophila](https://doi.org/10.7554/eLife.66499)

Inputs — [zhao_replicates.csv](../data/assays/zhao_replicates.csv), [odours.csv](../data/assays/odours.csv), [pairs.csv](../data/assays/pairs.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| 4A CS+ | -16.372 | index point difference | group means, block minus driver |
| 4A CS- | -12.174 | index point difference | group means, block minus driver |
| 4B CS+ | -0.3233333 | index point difference | group means, block minus driver |
| 4B CS- | -3.1 | index point difference | group means, block minus driver |
| shared_role | 212 | common KC relays | 4 sides of 2 flies, contacts >= 5 |
| shared_role | 56 | common KC relays | 4 sides of 2 flies, contacts >= 10 |

## A08

[Heterosynaptic Plasticity Underlies Aversive Olfactory Learning in Drosophila](https://doi.org/10.1016/j.neuron.2015.11.003)

Inputs — [odours.csv](../data/assays/odours.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| DM1_lPN | 60.32609 | percent loss | 5 sides pooled, 50 Hz, contacts >= 5, weights halved |
| DM2_lPN | 22.09302 | percent loss | 5 sides pooled, 50 Hz, contacts >= 5, weights halved |
| DM1_lPN | 47.78013 | percent loss | 5 sides pooled, 100 Hz, contacts >= 5, weights halved |
| DM2_lPN | 10.48901 | percent loss | 5 sides pooled, 100 Hz, contacts >= 5, weights halved |
| DM1_lPN | 41.11089 | percent loss | 5 sides pooled, 150 Hz, contacts >= 5, weights halved |
| DM2_lPN | 10.64022 | percent loss | 5 sides pooled, 150 Hz, contacts >= 5, weights halved |
| DM1_lPN | 58 | percent loss | 5 sides pooled, 50 Hz, contacts >= 10, weights halved |
| DM2_lPN | 1.886792 | percent loss | 5 sides pooled, 50 Hz, contacts >= 10, weights halved |
| DM1_lPN | 47.64565 | percent loss | 5 sides pooled, 100 Hz, contacts >= 10, weights halved |
| DM2_lPN | 4.901961 | percent loss | 5 sides pooled, 100 Hz, contacts >= 10, weights halved |
| DM1_lPN | 40.2214 | percent loss | 5 sides pooled, 150 Hz, contacts >= 10, weights halved |
| DM2_lPN | 4.656789 | percent loss | 5 sides pooled, 150 Hz, contacts >= 10, weights halved |
| greater_DM1_loss | 6 | settings | 3 rates x 2 thresholds |

## A09

[A Drosophila computational brain model reveals sensorimotor processing](https://doi.org/10.1038/s41586-024-07763-9)

Inputs — [screen_predictions.csv](../data/assays/screen_predictions.csv), [heldout.csv](../data/assays/heldout.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| spike | 0.4259819 | average precision | retrospective rank, 14/106 positive |
| spike | 23.50681 | RMSE pp | hold out stimulation groups for fraction calibration |
| spike | -44.891 | mean bias pp | 14 responder types |
| peak | 0.6147091 | average precision | retrospective rank, 14/106 positive |
| peak | 21.78922 | RMSE pp | hold out stimulation groups for fraction calibration |
| peak | -33.35188 | mean bias pp | 14 responder types |
| reserve | 0.622422 | average precision | retrospective rank, 14/106 positive |
| reserve | 23.68338 | RMSE pp | hold out stimulation groups for fraction calibration |
| reserve | -41.09422 | mean bias pp | 14 responder types |
| published | 0.7215201 | average precision | retrospective rank, 14/106 positive |
| published | 18.9147 | RMSE pp | hold out stimulation groups for fraction calibration |
| published | -25.50959 | mean bias pp | 14 responder types |

## A10

[Connectome simulations identify a central pattern generator for fly walking](https://doi.org/10.1038/s41586-026-11195-y)

Inputs — [slopes.csv](../data/assays/slopes.csv), [motor_draws.csv.gz](../data/assays/motor_draws.csv.gz)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| positive_animal_slopes | 6 | flies | 7 flies |
| mean | 1.887665 | Hz per 10x light intensity | t interval, 7 flies |
| CI_low | 0.07508897 | Hz per 10x light intensity | t interval, 7 flies |
| CI_high | 3.70024 | Hz per 10x light intensity | t interval, 7 flies |
| t_test | 0.04359159 | two-sided P | 7 flies, exploratory sensitivity |
| sign_test | 0.125 | two-sided P | 7 flies, exploratory sensitivity |
| sign_flip_mean | 0.0625 | two-sided P | 7 flies, exploratory sensitivity |
| strict | 505 | draws | 512 draws, E2 frequency over 4 nonzero drive levels |
| at least one decrease | 4 | draws | 512 draws, E2 frequency over 4 nonzero drive levels |
| tie without reversal | 3 | draws | 512 draws, E2 frequency over 4 nonzero drive levels |
| positive_overall_slope | 512 | draws | 512 draws, E2 vs log10(drive) |
| with_feedback_removed | 0 | rhythmic outputs | 512 draws, drive 250 |

## A11

[Connectome simulations identify a central pattern generator for fly walking](https://doi.org/10.1038/s41586-026-11195-y)

Inputs — [leg.csv](../data/assays/leg.csv), [motor_draws.csv.gz](../data/assays/motor_draws.csv.gz)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| flexor_input_0 | 0 | rhythmic outputs | 1024 draws per input |
| flexor_input_1 | 0 | rhythmic outputs | 1024 draws per input |
| any_rhythm | 0 | settings with a rhythmic motor output | 36 settings, 9 outputs |

## A12

[Neuronal control of Drosophila walking direction](https://doi.org/10.1126/science.1249964)

Inputs — [mdn_shape.csv](../data/assays/mdn_shape.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| peak_time | 326 | ms | assumed positive final edge |
| peak_voltage | 0.8460724 | mV | negative trace is algebraic sign reversal |

## A13

[Neural circuit mechanisms for steering control in walking Drosophila](https://doi.org/10.7554/eLife.102230)

Inputs — [weight_control.csv](../data/assays/weight_control.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| serial_minimum | 7 | directions | 7 directions across 4 specimens |
| LAL051_product | 7 | directions | 7 directions across 4 specimens |
| ratio_min | 10.26539 | fold | 7 primary directions |
| ratio_max | 26.10852 | fold | 7 primary directions |

## A14

[Neural signal propagation atlas of Caenorhabditis elegans](https://doi.org/10.1038/s41586-023-06683-4)

Inputs — [worm_stimulation.csv](../data/assays/worm_stimulation.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| auroc | 0.5284819 | AUROC | wt, 453/10119 indirect pairs |
| low | 0.4725146 | AUROC | wt, 453/10119 indirect pairs |
| high | 0.5838991 | AUROC | wt, 453/10119 indirect pairs |
| auroc | 0.5079205 | AUROC | unc31, 135/3614 indirect pairs |
| low | 0.4096499 | AUROC | unc31, 135/3614 indirect pairs |
| high | 0.6038173 | AUROC | unc31, 135/3614 indirect pairs |

## A15

[Functional connectomics spanning multiple areas of mouse visual cortex](https://doi.org/10.1038/s41586-025-08790-w)

Inputs — [signals_contrasts.csv](../data/assays/signals_contrasts.csv)

| Measure | Value | Unit | Population or analysis |
|---|---:|---|---|
| direct_mean | 0.0774553 | signal correlation | mouse visual cortex, existing analysis subset |
| value | 0.005297319 | correlation difference | match common neighbours = True, 299016 dependent comparisons |
| low | -0.001366107 | correlation difference | match common neighbours = True, 299016 dependent comparisons |
| high | 0.01196075 | correlation difference | match common neighbours = True, 299016 dependent comparisons |
| value | 0.01025928 | correlation difference | match common neighbours = False, 3177968 dependent comparisons |
| low | 0.004042717 | correlation difference | match common neighbours = False, 3177968 dependent comparisons |
| high | 0.01647584 | correlation difference | match common neighbours = False, 3177968 dependent comparisons |
