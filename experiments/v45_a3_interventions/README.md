# A3 — Frozen-model interventions (planned, not executed)

## Objective
Determine functional dependence on the anatomical branches and test whether observed gate collapse corresponds to suppression of useful evidence. Frozen model interventions do not establish why training caused a change.

## Preflight
Load trusted Drive checkpoints for E/F/G and C as appropriate, verify model config and source revision, strict state_dict loading, no optimizer updates, eval mode. Match test samples by stable source/image ID plus label and saved fingerprint. Before any intervention, reproduce original raw probabilities, gate weights and calibrated AUROC for each model with predefined numerical tolerances. Fail closed if replay differs; record runtime, hashes and reasons. Original baseline A is a separate reference, not an anatomical checkpoint.

## Interventions
| ID | Condition |
|---|---|
| I01 | Original learned fusion replay |
| I02 | Global-only fusion |
| I03 | Anatomy-only fusion, renormalized over active anatomical branches |
| I04 | Remove graph branch |
| I05 | Remove ROI branch |
| I06 | Remove structural branch |
| I07 | Uniform weights among active branches |
| I08 | Controlled predicted-cup erosion |
| I09 | Controlled predicted-cup dilation |
| I10 | Controlled disc perturbation with nested cup constraint |

Keep features and classifier fixed for gate-only interventions. For mask perturbations, recompute all dependent anatomical features consistently; distinguish gate-frozen and gate-recomputed variants. Use multiple predeclared perturbation strengths; record actual mask changes. For a nearly zero remaining gate mass, flag undefined renormalization or use a separately named equal-weight fallback. Do not infer clinical accuracy from out-of-distribution counterfactual features.

## Evaluation
Report per-condition AUROC/AUPRC, paired differences, feature norms, logit changes, actual gate values, segmentation effects, and confidence intervals. Preserve original calibration/threshold for operating-point comparisons; if recalibration is needed, use source validation only and report separately. ORIGA is exploratory because A1/A2 informed the hypotheses. Save new files in a separate versioned Drive folder; keep original models untouched. No training or final confirmation claims until results exist.
