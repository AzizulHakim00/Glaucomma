# A3.1 — Scientific evidence audit (completed)

The A3 and A1 lightweight archives were verified (16/16 and 65/65 evidence hashes, respectively). All 48 conditions, all 31,200 predictions and 650 matched identities were checked. Metrics and 1,000-draw stratified paired bootstrap intervals reproduced to maximum error 1.11e-16. Current image/mask hashes are not historical byte verification; model weights are excluded.

## Evidence tables (original bytes preserved)
- [Reproduced metrics](metric_reproduction.csv)
- [62 DeLong/Holm comparisons](paired_delong_holm.csv)
- [Adaptive versus frozen gates](adaptive_vs_frozen.csv)
- [Intervention diagnostics](intervention_diagnostics.csv)
- [vCDR by class](vcdr_by_class.csv)
- [Original intervention summary](../v45_a3_interventions/original_intervention_summary.csv)
- [Replay audit](../v45_a3_interventions/replay_audit.csv)
- [Integrity](integrity.json)
- [Audit methods and limitations](audit_notes.txt)

## Interpretation
Holm correction across 62 exploratory AUROC comparisons (46 vs original and 16 adaptive minus frozen) retains 18 at 0.05. E global-only delta -0.02396 (adjusted p=0.000831), ROI removal -0.02663 (p=0.0000382), structural removal -0.00629 (p=0.000303), uniform fusion -0.04137 (p=0.003769). Direct graph removal +0.00375 (adjusted p=0.067965) is inconclusive. Do not infer graph causality from unmatched A1 schedules.

E anatomy weighted-norm share 0.24855064; F 0.000134808. These are averages of per-image weighted norm shares, not exact logit attribution. F global-only AUROC 0.72061 versus E 0.77523: poorer global representation and/or head may also contribute; gate collapse alone is insufficient as a full explanation.

E adaptive cup dilation r1 AUROC 0.82329 (original 0.79919), AUPRC 0.59090, specificity 0.22614 (original 0.53734), mask vCDR MAE 0.14224 (original 0.11424), unchanged sensitivity at 95% specificity 0.27381. Do not promote artificial dilation to final model. Adaptive vs frozen under identical perturbations shows substantial differences, e.g. cup dilation r1 +0.02637 (adjusted p=0.00205), cup erosion r2 -0.02413 (p=0.00133). Perturbations are on predicted feature-map probabilities, not lesions or real clinical change.

Reference vCDR derived from resized annotation masks. For glaucoma cases, regression mean signed error E -0.15047, F -0.22812. Binary reference and soft ratio definitions differ; no independent clinical measurement. This motivates measurement consistency, not a clinical accuracy claim.

Single seed, two checkpoints, reused ORIGA as exploratory development data, image-level inference, no patient-level independence verified. A3.1 is not independent external validation. Next: C/G extension and source-only probes.
