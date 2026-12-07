# Notebook and runner index

## Current runnable notebooks

- [A3.2 C/G CPU single cell](Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb) · [Python source](Glaucomma_V45_A3_2_CPU_single_cell.py) · [Open in Colab](https://colab.research.google.com/github/AzizulHakim00/Glaucomma/blob/main/notebooks/Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb). Ready, private checkpoint replay pending.
- [A3 E/F CPU single cell](Glaucomma_V45_A3_CPU_Single_Cell.ipynb) · [Python source](Glaucomma_V45_A3_CPU_single_cell.py). Completed E/F replay on CPU; results archived in experiments/v45_a3_interventions.
- [Historical GPU-required A3](legacy/Glaucomma_V45_A3_Single_Cell.ipynb) · [Python source](legacy/Glaucomma_V45_A3_single_cell.py). Superseded by CPU-compatible version; retained only for provenance.

CPU runners load trusted original Drive checkpoints, verify pinned sources and replay, commit chunk progress every 32 images, preserve original weights, and write CSV/JSON plus optional PKL and lightweight evidence ZIP. A changed runtime or configuration can generate a distinct signature. No saved fundus images. No new training. Notebook and source bytes match the delivered artifacts. C/G execution has not been validated on the user's private checkpoints.

## Original training notebooks

- [V4.5 A–G single-cell Python source](v45_ablation_single_cell.py): byte-identical copy of the existing root file `v.5 Ablation` at the pre-archive revision. The historical runner is preserved for provenance, not advertised as a newly tested or corrected training implementation.
- [V4.5 ORIGA notebook](../Glaucomma_RimGraphDG_V45_ORIGA.ipynb)
- [V4.5 CPU mask audit](../Glaucomma_RimGraphDG_V45_CPU_MASK_AUDIT.ipynb)
- [V4.4 notebook](../Glaucomma_RimGraphDG_V44_Single_Cell.ipynb)

The A1 runner downloads the original immutable V4.5 source. The user recovered training after a Drive mounting issue; the exact executed local modifications have not been independently captured. Before rerunning, check existing mount, ensure actual Drive write access, preserve checkpoints, and verify code/configuration hashes. Known issues: absolute-path pairing across sessions, pilot/full signature coupling, non-atomic Drive mirroring in the historical implementation, incomplete RNG/scaler restoration, different ablation stages/budgets. Do not assume the archived code fixes these.
