# A1 — Original A–G ORIGA ablation

Status: completed pilot, not full multi-domain study. Saved completion timestamp: 2026-12-07 17:28:09 (timezone not specified). Seed 2029; ORIGA 650 images (168 glaucoma, 482 normal). Training 1,456; validation 364; G1020 + REFUGE.

## Evidence
- [Metrics](metrics_summary.csv): selected columns, rounded to six decimals, transcribed from the verified A2 original-metrics table.
- [Data audit](dataset_audit.csv): aggregate labelled counts and mask validity.
- [Experiment plan](ablation_plan.csv): intended configurations.
- [Run metadata](run_metadata.json): key saved run settings; summary, not the exact original JSON.

The private original export is `rimgraph_ablation_v1_LIGHTWEIGHT_EVIDENCE.zip`; full Drive archive is `rimgraph_ablation_v1.zip`. The original export contains 65 hashed evidence files plus export manifest; individual predictions, histories, splits, configs, original paired statistics. Full checkpoints are not included here. The original pairwise output failed B/C and F/G due to changing absolute paths; see A2 for corrected evidence. No GPU retraining was done during the repository archive update.
