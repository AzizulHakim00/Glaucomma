# Notebook and runner index

- [V4.5 A–G single-cell Python source](v45_ablation_single_cell.py): byte-identical copy of the existing root file `v.5 Ablation` at the pre-archive revision. The historical runner is preserved for provenance, not advertised as a newly tested or corrected training implementation.
- [V4.5 ORIGA notebook](../Glaucomma_RimGraphDG_V45_ORIGA.ipynb)
- [V4.5 CPU mask audit](../Glaucomma_RimGraphDG_V45_CPU_MASK_AUDIT.ipynb)
- [V4.4 notebook](../Glaucomma_RimGraphDG_V44_Single_Cell.ipynb)

The A1 runner downloads the original immutable V4.5 source. The user recovered training after a Drive mounting issue; the exact executed local modifications have not been independently captured. Before rerunning, check existing mount, ensure actual Drive write access, preserve checkpoints, and verify code/configuration hashes. Known issues: absolute-path pairing across sessions, pilot/full signature coupling, non-atomic Drive mirroring in the historical implementation, incomplete RNG/scaler restoration, different ablation stages/budgets. Do not assume the archived code fixes these.
