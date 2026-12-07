# A2 — CPU evidence audit and statistical repair

Completed on the uploaded lightweight evidence archive (65/65 recorded hashes matched; archive CRC passed). The audit joined predictions by unique ORIGA filenames and checked labels against the saved test manifest, recovering all 650 matched sample identifiers for all seven models. Historical paths differed between Kaggle and kagglehub cache locations. No saved split fingerprint or source/image_key overlap. This does not verify historical image bytes, historical per-model split manifests, patient independence, near duplicates or model weights.

## Audit tables
- [All 21 paired contrasts](paired_deltas_repaired.csv): AUROC and AUPRC differences, model B minus model A within each named pair, 5,000 stratified image-level bootstrap draws, seed 2029, 95% percentile intervals.
- [Fusion gates and internal vCDR](fusion_gate_audit.csv)
- [Training history audit](training_history_audit.csv)
- [Split class counts](split_counts.csv)
- [Audit notes](audit_notes.txt)
- [Full original metrics table](original_metrics_verified.csv)
- [Original metrics summary](../v45_a1_origa/metrics_summary.csv)

The paired, fusion, history and split CSV tables are archived from the A2 audit output; metrics summary is rounded separately.

## Scientific findings
A/E improves AUROC +4.69 pp [1.34, 8.09] and AUPRC +5.78 pp [0.17, 11.07]. D/E improves AUROC +2.98 pp [0.16, 5.79], but differs in training schedule and structural features. E/F reduces AUROC −7.86 pp [−10.71, −5.06] and AUPRC −12.12 pp [−15.74, −7.85]. F/G improves AUROC +2.10 pp [−1.97, 6.25], inconclusive. E/G reduces AUROC −5.76 pp [−9.30, −2.18].

E mean gates: global 62.56%, local 25.46%, graph 8.90%, structural 3.08%. F: global 99.974%; all 650 samples have global gate >=0.99. G redistributes weight toward graph (47.78%). Gate weight is not equal to functional contribution, which also depends on feature magnitudes and classifier. The observed association motivates A3, not a causal claim.

E has smallest observed internal vCDR disagreement among C–G (MAE 0.0331, Spearman 0.8972). This compares two predicted quantities, not ground-truth vCDR. E has lowest Brier and NLL; F lowest ECE. E's high-specificity sensitivity is only 0.2738. Cup Dice remains around 0.73.

Intervals are exploratory, unadjusted, conditional on one trained seed. Multiple comparisons, path-independent historical provenance, full random/scaler state restoration, source-level matched controls and independent external validation are outstanding.
