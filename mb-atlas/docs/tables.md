# Reading the results

Use input, output and side as the route key. The original screen gives 114 × 5 = 570 rows and the extended one 811 × 5 = 4,055. One stimulus per input and side excites multiple outputs. Do not count the outputs as independent stimulation trials.

## Membership, time and silence

- `reference/atlas114.csv` and `reference/atlas811.csv.gz` use the same fields. The stimulus is independent Poisson drive per source cell. The reference rate is 100 Hz. Each run starts at rest and lasts 1,000 ms. Trial indices start at 0. Endpoint counts are type-level. The masks and computation act on individual neurons.
- `groups` lists structural groups. `firing_groups` lists groups with a relay spike in at least one trial of this pair. `n_groups` and `n_firing` are missing in HR. `trials_kc` and `trials_target` count trials with any relay or target spike. `responded_half` tests the individual side. Apply `five_side_min_trials >= 15` for the joint rule.
- `kc_ms` and `target_ms` are medians of first-event times in responding trials. `delay_ms` is the median of within-trial differences for trials with an output. This is not a monosynaptic latency. Missing event times are undefined.
- In full mode, join `results/contacts.csv.gz` to `results/cell_activity.csv.gz` by input, side and kc. Each partner entry encodes native ID and contact count separated by @. Restrict to the initial 570 route keys for 38,578 KC–pair memberships, 4,590 indexed group–pair memberships and 5,048 unique indexed cells. HR has no group IDs. The separate four-side aMe26 control is excluded from the 811 pairs.
- `results/trial_times.csv.gz` contains first-spike times and counts per pair and trial. `results/group_activity.csv.gz` and `results/output_cells.csv.gz` provide the corresponding group and target detail. `reference/audit198.csv` retains all 198 groups including uncovered singletons.

## Output preferences

- `results/deletion_masks.csv.gz` lists native cell IDs, pool size, dose, method and repeat number. Random and subtype-matched blocks are sampled without replacement within each draw. Inputs are indexed separately. Use the frozen lists across repeat trains.
- `reference/matched.csv` gives paired denominators. Rows ref100 and same give the original 30 and repeat 90 trials. Marginal rows of effects.csv are descriptive for individual arms and need not have these denominators. Total variation equals half the sum of the absolute differences in output fractions. Each nonsilent profile contributes once to its mean.
- `results/new90.csv` and `results/first30.csv` contain intact, input-ranked and product-ranked leaders B, I and P. An empty value denotes silence or a tie. N columns give totals, gap columns the first-minus-second share. `reference/margins.csv` uses the minimum gap across all three runs, keeping strict leaders even at the zero cutoff. `same_transition` in repeatability.csv requires the same initial and final identities in both stimulus sets.
- `reference/dp_probe.csv` contains batch all (90 trials) and consecutive batches 0–8 of ten trials. Dash denotes silence or a tie. A07 and A08 in the assay register use a different protocol from this perturbation.

## Replaying an independent solver

Use the ordered source cells in data/network, the published thresholds, seed and the 0.1 ms stimulus routine in code/engine.py. The alternative integrator in code/clock.cpp is a numerical check. It is not an independently delivered sparse simulator. After full mode, align the output schema with results/trial_times.csv.gz or results/replay.csv. Invoke `python code/validate_solver.py atlas FILE.csv.gz` or `python code/validate_solver.py visual FILE.csv`. The visual table includes seven aMe12 target types. Six are present in the older export, for 3,600 comparisons. A failed comparison writes solver_differences.csv. Use the sub-millisecond clock tolerance only when update conventions are identical.
