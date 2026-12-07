# A3.2 — C/G extension (code ready; run pending)

No results yet. Reuse the original C_roi_vcdr and G_prototype_alignment checkpoints; do not repeat E/F. CPU FP32 inference only, with mandatory early/full prediction replay and reference E/F source, split and current image/mask byte provenance checks.

[Open single-cell Colab notebook](https://colab.research.google.com/github/AzizulHakim00/Glaucomma/blob/main/notebooks/Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb) · [Notebook](../../notebooks/Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb) · [Python](../../notebooks/Glaucomma_V45_A3_2_CPU_single_cell.py)

Defaults: MODEL_IDS=['C','G'], DEVICE_MODE='cpu', CPU_THREADS=4 (capped by available CPUs), RESUME=True, EXPORT_MODEL_PKL=['C'], BOOTSTRAP_DRAWS=1000, PERTURB_RADII=[1,2], CHUNK_SIZE=32, EXPERIMENT_VERSION='a3_2_v1'. C has no active graph branch, so graph removal is excluded. 23 C + 24 G conditions, 30,550 expected records if both replay passes and all conditions have full coverage. Combined with E/F: 95 model-condition evaluations, 61,750 expected records. These are plan counts, not measured outcomes.

Original Drive folders are read-only. New outputs use rimgraph_a3_2_v1_<signature>; same runtime/configuration needed to reuse committed chunks. Export lightweight ZIP excluding checkpoints/PKL/images. Upload it for independent A3.2 audit. Do not tune on ORIGA; C/G analysis remains exploratory. No GPU training required.

Follow with A3.3 source-train-only probes, source validation for selection and calibration; external results are exploratory. A4 matched controls and A5 multi-domain/multi-seed confirmation remain pending.
