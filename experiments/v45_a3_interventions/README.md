# A3 — E/F frozen-model interventions (completed)

## Execution record
CPU FP32, 2 logical threads, batch 2, ORIGA 650 images, seed 2029 checkpoints. 24 conditions per model, 48 total, 31,200 predictions. Current images matched all saved perceptual fingerprints. Both E/F passed full replay with identical AUROC/AP to A1. No training. Original checkpoint bytes are not in the lightweight archive.

- [Original intervention summary (48 rows)](original_intervention_summary.csv)
- [Replay audit](replay_audit.csv)
- [Independent A3.1 audit](../v45_a3_1_audit/README.md)
- [CPU notebook](../../notebooks/Glaucomma_V45_A3_CPU_Single_Cell.ipynb)

Private Drive output: `MyDrive/Glaucomma_RimGraphDG/rimgraph_a3_v1_cf65803659aa/`; evidence archive `rimgraph_a3_v1_cf65803659aa_LIGHTWEIGHT.zip`. Private predictions and checkpoints are not published. C/G are separate planned A3.2 work.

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
| I03b | Anatomy-only uniform fusion |
| I04 | Remove graph branch |
| I05 | Remove ROI branch |
| I06 | Remove structural branch |
| I07 | Uniform weights among active branches |
| I08 | Controlled predicted-cup erosion |
| I09 | Controlled predicted-cup dilation |
| I10 | Controlled disc perturbation with nested cup constraint |

Keep features and classifier fixed for gate-only interventions. For mask perturbations, recompute all dependent anatomical features consistently; distinguish gate-frozen and gate-recomputed variants. Use multiple predeclared perturbation strengths; record actual mask changes. For a nearly zero remaining gate mass, flag undefined renormalization or use a separately named equal-weight fallback. Do not infer clinical accuracy from out-of-distribution counterfactual features.

## Evaluation
Report per-condition AUROC/AUPRC, paired differences, feature norms, logit changes, actual gate values, segmentation effects, and confidence intervals. Preserve original calibration/threshold for operating-point comparisons; if recalibration is needed, use source validation only and report separately. ORIGA is exploratory because A1/A2 informed the hypotheses. Save new files in a separate versioned Drive folder; keep original models untouched. Results are exploratory and do not establish causal effects of training or generalization to new patients/datasets.
