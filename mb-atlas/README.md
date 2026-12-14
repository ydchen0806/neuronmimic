# Kenyon cell perturbations and mushroom body output

This directory accompanies *Kenyon cell perturbations separate spike loss from shifts in Drosophila mushroom body output*. It contains the cell-level feedforward model, a fixed-clock cross-check, linked route tables, and comparisons with 15 experiments from 13 publications. It is a self-contained analysis in the NeuronMimic repository. The package at the repository root is not required.

[15 experimental comparisons](docs/assays.md) · [Input files and DOI links](data/assays/index.csv) · [114 pairs](reference/atlas114.csv) · [811 pairs](reference/atlas811.csv.gz) · [Results](reference/matched.csv) · [Data credits and terms](DATA.md)

## Reproduce

Tested on Linux with Python 3.12 and g++ (C++17). Use a clean environment. All simulation inputs are included. The numerical workflow runs on CPU with up to five processes. The network is needed only to obtain the repository and install dependencies.

```bash
git clone --depth 1 --branch mb-atlas-v1 https://github.com/ydchen0806/neuronmimic.git
cd neuronmimic/mb-atlas
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py quick
```

| Command | Work performed |
|---|---|
| `python reproduce.py assays` | Recalculate and check 102 reference values across A01–A15, the A07 choice estimates and the A09 confusion matrix. |
| `python reproduce.py quick` | Also calculate the switch margins and repeatability from archived profiles, then render Figs. 5 and 8 as vector PDFs. No C++ compiler is needed. |
| `python reproduce.py network` | Run the assay checks and rebuild the neural comparisons for A01–A03 and A07–A08 from edges. A03 uses connectivity counts. |
| `python reproduce.py full` | Run the above network checks, stimulate the full atlas, compare equal-size blocks and two solver implementations, repeat with new trains, check the reference tables and rebuild the figures from new outputs. |

Each command checks SHA256SUMS for input and reference files. Run the commands sequentially from this directory, without Python's -O flag. Outputs are written to `results/`. Re-running writes over generated results. `reference/` remains untouched. Files with the extension .csv.gz are compressed CSV tables. Read cell IDs as strings or 64-bit integers.

## What to look for

* **Route membership.** A single KC must receive and make at least five contacts per cell pair. A recurrent pair has a qualifying relay in each of FL and FR (FlyWire), ML and MR (maleCNS), and HR (right hemibrain). The four indexed sides contain 9,241 KCs. HR contributes to recurrence but has no group assignment. The initial and extended catalogues include 5,048 and 8,249 indexed KCs, respectively.
* **Evoked responses.** With 30 one-second trials at 100 Hz per source cell, 42 of the 811 recurrent pairs have an output spike at least once on every side. Twelve meet the criterion of at least 15 responding trials per side. These are model responses under imposed drive.
* **Perturbation.** The I rule ranks relays by input contact count. P ranks them by input count times output contacts summed over all 35 output types. Block the highest-ranked tenth, rounded up. For a given stimulus the same input trains are replayed before and after each block. A 90-trial repeat uses new trains and the same masks. Pooled loss includes all 275 profiles. The 163 profiles with responses in all three conditions contribute to total variation of output shares. Among 151 profiles with unique leaders, I and P change the leader in 24 and 47. Requiring a five-percentage-point lead in all conditions leaves 6 and 16 changes across 86 profiles.
* **Interpretation.** Trial sets reuse the same three reconstructions. The two selected specimens cannot establish a sex effect. A change in rank can occur even when all absolute responses decline. The 15 comparisons include partial and negative results. No new animal data were collected.

## Data map

| Location | Contents |
|---|---|
| [Network](data/network) | Filtered directed cell edges and ordered cell rosters by side. The alternative FlyWire exports change weights and eligible edges. |
| [Metadata](data/atlas) | Original endpoint universe, recurrent candidates, fixed group assignments, single-cell coverage, upstream checksums and archived visual controls. |
| [Assays](data/assays) | Processed measurements, neural readouts and summary inputs, linked to each paper by case ID. |
| [Code](code) | LIF integrators, comparison scripts, matched interventions, repeated trains, ranking baselines and plotting routines. |
| [Reference](reference) | Frozen numerical targets, including all side-specific recruitment records and denominators. |
| [Column definitions](docs/tables.md) | Joins, missing values, mask IDs, units and comparisons with another solver. |

This release starts with curated connectivity tables and a fixed partition. It does not rerun EM tracing or clustering. The full mode reconstructs the atlas interventions and two numerical figures. The historical cable, motor, cross-species and behavioural comparisons use the source levels stated in the assay register. This is not a release of raw imaging or the separate sparse implementation.

## 中文说明

进入本目录后，先运行 `python reproduce.py quick`。读者可核对 15 项文献对照和 102 条数值，并重新生成图 5 和图 8。运行 `python reproduce.py full` 将从已整理的连接表重新执行刺激、阻断、换表和重复试验。A01–A15 包括实测数据再分析、静态结构对照、模型比较和未复现项目。各项可复算到哪一步，见[实验索引](docs/assays.md)。原始数据的使用条件见 [DATA.md](DATA.md)。

## Citation and licence

Cite this branch by its exact commit and cite the original studies linked above. The original analysis scripts in this directory are released under [MIT](LICENSE-CODE). [Source-specific conditions](DATA.md), including FlyWire's non-commercial terms, apply separately to data. No licence change is made outside this directory.
