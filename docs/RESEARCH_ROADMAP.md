# Research chronology and roadmap

Updated 2026-12-10. Preserve earlier checkpoints and immutable experiment directories. Original V4.5 source revision: d71c11be1a13a25ed0352cdde01453c17b234429.

## Completed
- V4–V4.5: baseline architecture, training and mask audit safeguards.
- A1: seven ablations, seed 2029, ORIGA held out; A2 statistical pairing repair and gate audit.
- A3/A3.1: E/F frozen intervention replay and independent audit.
- [A3.2 — Combined frozen interventions](../experiments/v45_a3_2_cg/README.md): Complete; independently audited. C/G and earlier E/F; 95 conditions, 61,750 ORIGA prediction records. 123 paired DeLong contrasts, 33 retained after Holm. E ROI and structural removal lower AUROC; G graph removal is inconclusive. F global gate collapse does not explain all negative transfer.
- [A3.3 — Frozen feature probes](../experiments/v45_a3_3_probes/README.md): Complete; independently audited. 38 fitted probes + four native references, 42,588 prediction records. 190 regularization fits; source-validation selection. 75 paired contrasts, 19 retained after Holm. Structural features remain useful in F/G; superiority over native classifiers is not established.
- [A3.4 — Structural-prior decision fusion](../experiments/v45_a3_4_decision_fusion/README.md): Complete; independently audited. 54 new configurations and 42 references; 97,344 prediction records; 5-fold source-train head OOF scores. 131 paired comparisons, 16 retained after Holm. Ordinary simplex suppresses structural scores; 40% floor improves exploratory ORIGA AUROC versus simplex in C/F/G after Holm, not established versus native. No independent test-set confirmation.
- [A3.5 — Source-domain failure analysis](../experiments/v45_a3_5_domain_failure/README.md): Complete; independently audited. 90 glaucoma probes, 45 domain probes, 32,760 source-validation prediction records. 120 comparisons, 3 retain statistical evidence after Holm, all degradations in listed directions. Structural pooled G1020 AUROC 0.4213–0.4991 vs REFUGE 0.8911–0.9340. No new ORIGA evaluation.
- [A3.6 — Ground-truth consistency audit](../experiments/v45_a3_6_ground_truth/README.md): Complete; independently audited. 1,820 historical mask and label records matched. 38 suspected rim/cup reversals and one ambiguous compact mask. Candidate vCDR validation AUROC 0.434714 G1020 vs 0.943142 REFUGE. None of 28 measurement contrasts survives Holm. Resolution changes do not explain the gap. No original data modified.
- [A3.7 — G1020 semantic verification](../experiments/v45_a3_7_semantic/README.md): Complete; independently audited. 790 G1020 cups match named polygon label 2 perfectly; 1,016 discs verified; 11 historical reversals supported. Four unresolved G1020 training cases; 226 verified disc-only cases. All 800 REFUGE records pending at this stage. All classification labels retained.
- [A3.8 — Exact-reference REFUGE verification](../experiments/v45_a3_8_refuge/README.md): Complete with unresolved references; independently audited. Separate Kaggle mirror victorlemosml/refuge2 version 1: 800 pairs found; 400 exact-byte image matches and perfect semantic Dice. 400 original validation partition pairs rejected for dimension mismatch (1634x1634 vs 1940x1940). 15 REFUGE reversals supported; 26 total. 1,416 disc and 1,190 cup targets verified; 404 unresolved. Mirror provenance unauthenticated, training unauthorized.

- [A3.8.1](../experiments/v45_a3_8_1_alignment/README.md): complete; 0/400 new alignments.
- [A3.8.2](../experiments/v45_a3_8_2_identity/README.md): complete; controls passed; 0 new identities from 1,422 shortlisted candidates. End mirror recovery.

## In progress
- [A4.1](../experiments/v45_a4_1_matched_supervision/README.md): H epoch 13, checkpoint attempt 4,560/21,840; C not observed starting.

## Next action
- [ ] Confirm reference provenance and resolve or mask unresolved supervision. Preserve classification labels. Do not equate annotation agreement with clinical truth.
- [ ] Finish A4.1 fixed 30-epoch arms; audit final evidence and paired comparisons.
- [ ] A4.2 matched adversarial-strength and prototype-only controls.
- [ ] A5 multi-seed/multi-domain confirmation with patient grouping and untouched external cohort.
- [ ] V5 reliability-aware anatomy-preserving architecture; source-only selection, calibration, robustness and independent evaluation.
- [ ] Manuscript and reproducibility package.

A4.1 is the first new deep training after A1; interim logs only. ORIGA is now exploratory because it has been repeatedly evaluated. Single seed, patient independence unverified, third-party REFUGE reference provenance unauthenticated. Do not claim SOTA, clinical validity or causal effects from frozen probes.
