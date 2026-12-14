# Sources, credits and reuse

This release contains selected connectivity records, case-level measurements, derived tables and model outputs. All analyses use the indicated versions. Please cite the original data creators and publications when reusing their material. The code licence in this directory applies to the original analysis software here only. It does not relicense upstream data, article content, or the parent repository.

## Connectomes

* **FlyWire FAFB v783**. FlyWire Consortium, Dorkenwald et al., [Nature, 2024](https://doi.org/10.1038/s41586-024-07558-y), and Schlegel et al., [Nature, 2024](https://doi.org/10.1038/s41586-024-07686-5). See the [public release and credit guidelines](https://join.flywire.ai/guidelines) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the FlyWire Consortium, the Princeton and Cambridge groups, proofreaders and annotators. FAFB image volume by Zheng et al., [Cell, 2018](https://doi.org/10.1016/j.cell.2018.06.019). Standard and Princeton tables are alternative estimates for the same female specimen. The noncommercial condition applies to FlyWire data even when included in combined tables.
* **MaleCNS**. Janelia FlyEM, Berg et al., [Cell, 2026](https://doi.org/10.1016/j.cell.2026.08.015). We used v0.9 weighted edges matched to the archived v1.0 group roster. See the [MaleCNS download and CC BY terms](https://male-cns.janelia.org/download/).
* **Hemibrain v1.2**. Janelia FlyEM, Scheffer et al., [eLife, 2020](https://doi.org/10.7554/eLife.57443) and Li et al., [eLife, 2020](https://doi.org/10.7554/eLife.62576). See [FlyEM hemibrain and CC BY terms](https://janelia.org/project-team/flyem/hemibrain).
* The historical descending-path comparison in A13 includes summaries from [BANC](https://doi.org/10.1038/s41586-026-10735-w). It does not add a fourth brain to the atlas intersection.

[Original file locations and checksums](data/atlas/sources.json) identify the upstream snapshots. This distribution filters by side, cell class and contacts, adds group and stimulus identifiers, and calculates new simulation and summary tables. It contains no EM volumes. The complete upstream anatomy is not required for the included simulations. Do not assume that contact weights are physiological conductances.

## Published experiments

The [assay register](data/assays/index.csv) links all entries to their papers. [Input checksums and case IDs](data/assays/sources.csv) identify the retained CSVs. We selected numerical measurements, model predictions and aggregate results needed for the listed computations. No article figures or full source workbooks are included. Keep the source attribution, check the original papers and deposits for their individual terms, and obtain the original data there when extending an analysis.

A03–A05 and A07 use published eLife measurements or derived errors. A07 retains reciprocal performance indices from Zhao et al., Fig. 4A–B. A09 contains class-level observations and simulation scores aligned to [Shiu et al.](https://doi.org/10.1038/s41586-024-07763-9), Fig. 2 and Supplementary Table 3. A10 uses seven per-fly slopes tabulated from [Pugliese et al.](https://github.com/smpuglie/Pugliese_2026). The reduced circuit draws and negative results are our calculations. A14 and A15 are summary-level comparisons derived from the [worm functional atlas](https://doi.org/10.1038/s41586-023-06683-4) and [MICrONS](https://doi.org/10.1038/s41586-025-08790-w). No mouse imaging or restricted raw records are included.

The source papers and repositories have not endorsed these reanalyses. The MIT licence does not cover these tables. For standalone reuse of our derived tables, please attribute the MB Atlas contributors and the original studies and preserve upstream restrictions.
