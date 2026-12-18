# Frozen KC units and output-specific relay coverage

This analysis asks how much of an output's pre-spike KC activity can be recovered from whole, pre-existing anatomical units. It is an extension to the [mushroom body atlas](../README.md). It uses the existing [source data and terms](../DATA.md), [engine](../code/engine.py) and [cell and edge lists](../data/network). The results describe simulations, with independent random trains on fixed reconstructions. They do not measure accuracy against animal labels.

## From a circuit candidate to an output response

Each of the 114 input-output types has a KC with at least five contacts on each of the two directed cell pairs in each of five reconstructions. Four sides have frozen group assignments (FlyWire L/R, maleCNS L/R). All 27,394 side-specific candidate relay memberships in these four sides map to exactly one group per KC. The group count stays 106 + 92. A KC may serve several outputs. HR is excluded from group-level statistics.

A trial is positive if at least one cell of the output type spikes in 1 second. A direct presynaptic KC counts once if its first spike plus 1.8 ms precedes the first output spike. Tied output cells contribute the union of their eligible presynaptic KCs. This temporal rule identifies possible contributors. Paired perturbations separately test model dependence.

The prespecified evaluation subset comprises 190 of 456 side-specific instances (76 of 114 types) with at least a 10% positive fraction in each of three earlier runs. The remaining cases are outside the confirmation subset. Of these 190 cases, 180 are olfactory, nine visual and one thermal. The stimulus is an imposed Poisson drive on the input cells.

## Two frozen selectors

- **Mean rule.** Rank units by average per-trial share of pre-spike relays in the earlier A+B runs. Retain through 95% cumulative share, resolving boundary ties inclusively. The earlier lists are included in frozen.csv as prior_mean_set.
- **Trial rule.** Rank using A alone (10,000 stimuli per task at 100 Hz). Select the shortest prefix, including ties, covering at least 90% of pre-spike relays in at least 95% of positive training trials. Column groups in frozen.csv holds the resulting lists. Neither selector relabels a KC. Across cases the median selection is 9 of a median 15 candidates. The means are 9.36 and 9.41 units for the trial and mean rules respectively.

The trial rule was motivated by the preliminary screen. A separate confirmation set uses four new batches of 1,000 stimuli per side and input at each of three rates. Outputs from one train are dependent measurements. Thresholds below use positive trials only. The 90/90 criterion requires at least 90% relay coverage in at least 90% of these trials.

| Hz | Mean-rule cases passing | Trial-rule cases passing | Trial rule, passing in all four batches | Lowest observed trial success rate |
|---:|---:|---:|---:|---:|
| 75 | 172 | 190 | 190 | 94.52% |
| 100 | 165 | 190 | 190 | 94.04% |
| 125 | 160 | 189 | 188 | 87.62% |

At 100 Hz the simultaneous lower confidence limits exceed 90% for all 190 cases (exact one-sided binomial limits with Bonferroni over 570 case-rate combinations). At 75 and 125 Hz the corresponding counts are 176 and 188. At 125 Hz ML-P252 falls below the criterion and FR-P240 misses it in one batch. A channel's share of *all* active KCs during a stimulus has a different denominator. Its median across the 190 cases in the previous fixed panel was 58.43%, with 25 cases above 90%.

## Paired tests and limitations

Each 100 Hz case reuses 250 stimuli per batch for removal, retention and eight uniformly permuted masks preserving the number of removed relay KCs. The two-layer feedforward structure allows branches outside the direct ancestors to be pruned. The program checks output counts and all relevant first-spike times against the intact network. Masks affect only the target readout being tested. They do not estimate effects on behavior, other targets or a recurrent brain.

Blocking the selected units reduced target spike counts by at least 90% in 179 cases. Removing the same number of random relays reached this threshold on average in 151 cases. Large sets can silence the model by construction. Keeping the selected units retained at least 90% of intact positive counts in 172 cases, and at least 90% of total spikes in 128. In MR-P804, all 28 relay KCs were also blocked one at a time on 4,000 trains per rate. The one KC in MR-043 caused the largest single-cell spike loss at each of the three rates.

On the screening drives, permuting KC memberships within subtype while preserving relay counts can also recover high coverage. For an equal budget of half the candidate units, rounding up, additionally matching exact incoming contact counts gave an average observed-minus-permuted difference of −0.025 percentage points across cases (4,999 randomizations per case, no case passed Holm correction). Only 53 cases had nonconstant central 95% permutation intervals. The coverage test alone cannot establish added predictive value beyond incoming contacts.

## Reproduction

Use the same Linux environment as the parent atlas with g++/C++17, NumPy, pandas and SciPy. Run from this directory. No network calls are made. Outputs and disposable caches go into build/. Use a clean working directory when changing model parameters or inputs.

~~~sh
python replicate.py smoke
python replicate.py all 8
~~~

The full command regenerates the trial selector from training batch A, replays 384,000 confirmation stimuli, checks the two masks on those trials, then executes the paired masks and the P804 cell scan. The fit, confirmation and paired stages can also be run in sequence separately. Tables for the earlier screen, contact null and targeted rare-event test are accompanying reference summaries. They are outside this command.

- frozen.csv and confirm_results.csv contain both fixed rules and the outcomes at each intensity. Each group list is pipe delimited. Each stimulus can drive several output types.
- paired_units.csv and P804.csv contain counts, percentages and first-spike latencies in ms among responding trials. The cell indices refer to the order of direct relays in the filtered network.
- edge_audit.csv, panels.csv, prior_channels.csv and unit_catalog.csv distinguish candidate membership from observed participation. In the earlier uniform panel, 177 of 198 units participated in a common channel across four batches. Among 2,880 unit-channel links observed at least once in the earlier A+B sample, 2,849 recurred in all four batches.
- rare_confirm.csv describes four additional batches of 250,000 stimuli per input restricted to two low-rate FL cases. P315 had 2 positives in a million and P336 had 9. Three additional units appeared in all four P336 batches. These targeted positives are too infrequent to count as common pathways.
- input_exact.csv contains the input-count-matched null control. A mask is compared to relabelings within the case and the same cell subtype and exact incoming contact total. The code for the independent confirmation uses the original cell assignments throughout.

