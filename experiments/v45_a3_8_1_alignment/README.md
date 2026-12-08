# A3.8.1 — Resolution-aware reference alignment

**Status:** Code ready; execution pending (2026-12-08).

Process only the remaining 400 REFUGE pairs. Pin prior input hashes, use image-only feature correspondence and held-out alignment checks, warp mask with nearest-neighbour only after acceptance. Fixed disc Dice >=0.98, cup Dice >=0.95, margin >=0.05. Do not relax thresholds to force coverage. Synthetic tests only; real results pending.

[Single-cell notebook](../../notebooks/Glaucomma_V45_A3_8_1_CPU_Single_Cell.ipynb) · [Python runner](../../notebooks/Glaucomma_V45_A3_8_1_CPU_single_cell.py)

See [evidence catalog](../../docs/EVIDENCE_CATALOG.md) for original private archive names and hashes. Public tables are aggregate excerpts rounded to six decimals where applicable, not a replacement for raw prediction-level evidence. No retinal images, individual predictions, feature arrays, private paths or model weights published. Single seed and repeatedly explored datasets; research use only.
