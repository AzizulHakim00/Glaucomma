# Research overview

## Problem and aim
Glaucoma-related optic nerve damage can manifest in optic disc, optic cup and neuroretinal rim anatomy. Fundus-image models face dataset shifts in cameras, illumination, populations, prevalence and annotation. The aim is to investigate whether anatomy-guided graph representations improve discrimination on unseen datasets. Fundus classification is screening research, not diagnosis.

## Objectives and research questions
1. Establish a pretrained global ConvNeXt-Tiny baseline.
2. Test joint optic disc/cup segmentation as auxiliary supervision.
3. Evaluate localized ROI and vertical cup-to-disc ratio (vCDR) features.
4. Investigate twelve angular sectors and their Fourier structural representation.
5. Evaluate graph attention and gated global/local/graph/structural feature fusion.
6. Investigate domain adversarial learning and class-conditional prototype alignment, including possible negative transfer.
7. Evaluate calibration, screening operating points, segmentation and paired uncertainty.
8. Confirm across datasets, independent seeds and an untouched external cohort.

## Data and methodology
The Kaggle bundle arnavjain1/glaucoma-datasets supplies 2,470 labelled images: G1020 1,020 (296 glaucoma), REFUGE 800 (80 glaucoma), ORIGA 650 (168 glaucoma). 400 unlabelled REFUGE images were excluded. Disc supervision is available for 2,470 images; valid cup supervision for 2,240 (G1020 790/1,020). Missing masks are not fabricated.

Preprocessing: verify labels and mask associations, canonicalize known laterality, crop retinal field of view, square-pad, resize to 320x320, synchronized geometric augmentation and training-only photometric augmentation, ImageNet normalization. The completed ORIGA fold has 1,456 training and 364 validation images from G1020/REFUGE and 650 external ORIGA images. The saved manifest has no source/image-key or fingerprint overlap between splits; historical bytes and patient grouping remain unverified.

## Architecture
ConvNeXt-Tiny extracts multi-scale features; GroupNorm FPN predicts nested disc and cup probabilities (cup probability multiplied by disc probability). Soft disc-centred ROI pooling uses a 20x20 grid. Mask-derived and regressed vCDR are linked by consistency loss. The 12 polar sectors each provide visual, disc/cup-area and rim features; the global node summarizes anatomy and visual features. Graph edges include adjacent sectors, opposite sectors, self and global connections. Two graph-attention layers use 128 hidden units and 4 heads. A Fourier magnitude spectrum summarizes the sector rim vector. Four 256-dimensional feature streams (global, ROI, graph, structural) are fused using softmax gates. The gate context is latent, not validated anatomical confidence. Sector orientation is image-relative where laterality is unknown.

## Training
Focal classification loss plus segmentation (BCE, Dice, boundary and containment), vCDR regression and consistency, optional domain classifier with gradient reversal and optional class-conditional prototype matching. Weights: segmentation 1.0, vCDR 0.20, consistency 0.10, domain 0.04, prototype 0.04. AdamW, learning rate 2e-4, backbone scale 0.1, weight decay 1e-4, dropout 0.25, physical batch 2, accumulation 2, mixed precision. Full-stage model warm-up: epochs 1–5 global+segmentation; 6–10 anatomy; then full. A has at most 12 epochs; B–G at most 30, patience 8. B–D use fixed feature stages; therefore D/E is not a strict isolated GAT comparison. Source-validation checkpoint selection and source-only temperature/threshold selection are intended. Checkpoint files are stored in Drive.

## Evaluation
AUROC, AUPRC, sensitivity, specificity, F1, MCC, Brier, NLL, ECE, OD/OC Dice and IoU. Sensitivity at 95% specificity and specificity at 90% sensitivity are descriptive ROC operating points, not deployed thresholds. Paired stratified bootstrap intervals are conditional on one trained seed; A1 paired intervals remain unadjusted; A3.1 applies Holm correction across 62 paired DeLong AUROC contrasts. Patient-level resampling has not been established. Gate weights and internal vCDR agreement are descriptive, not proof of anatomical causation or clinical correctness.

## Current findings
Model E leads discrimination; F shows poor discrimination and near-total global gate allocation. G partially recovers AUROC and changes fusion weights, but does not match E. Cup segmentation (~0.73 Dice) remains a weakness. A3/A3.1 confirm functional anatomical suppression in F and ROI/structural dependence in E; the graph-removal improvement is inconclusive after Holm adjustment. E adaptive gating is sensitive to predicted-mask changes, and annotation-derived vCDR shows class-dependent underestimation. A3.2 completed C/G frozen analysis; A3.3 completed source-only probes. Matched adversarial training controls are still required before causal claims. Proposed V5 targets anatomy preservation, reliability-guided fusion, perturbation consistency and measurement-consistent supervision. No SOTA, clinical-readiness or proven novelty claim is warranted.

## Subsequent evidence (A3.4–A4.1)

- [A3.4 — Structural-prior decision fusion](../experiments/v45_a3_4_decision_fusion/README.md): 54 new configurations and 42 references; 97,344 prediction records; 5-fold source-train head OOF scores. 131 paired comparisons, 16 retained after Holm. Ordinary simplex suppresses structural scores; 40% floor improves exploratory ORIGA AUROC versus simplex in C/F/G after Holm, not established versus native. No independent test-set confirmation.
- [A3.5 — Source-domain failure analysis](../experiments/v45_a3_5_domain_failure/README.md): 90 glaucoma probes, 45 domain probes, 32,760 source-validation prediction records. 120 comparisons, 3 retain statistical evidence after Holm, all degradations in listed directions. Structural pooled G1020 AUROC 0.4213–0.4991 vs REFUGE 0.8911–0.9340. No new ORIGA evaluation.
- [A3.6 — Ground-truth consistency audit](../experiments/v45_a3_6_ground_truth/README.md): 1,820 historical mask and label records matched. 38 suspected rim/cup reversals and one ambiguous compact mask. Candidate vCDR validation AUROC 0.434714 G1020 vs 0.943142 REFUGE. None of 28 measurement contrasts survives Holm. Resolution changes do not explain the gap. No original data modified.
- [A3.7 — G1020 semantic verification](../experiments/v45_a3_7_semantic/README.md): 790 G1020 cups match named polygon label 2 perfectly; 1,016 discs verified; 11 historical reversals supported. Four unresolved G1020 training cases; 226 verified disc-only cases. All 800 REFUGE records pending at this stage. All classification labels retained.
- [A3.8 — Exact-reference REFUGE verification](../experiments/v45_a3_8_refuge/README.md): Separate Kaggle mirror victorlemosml/refuge2 version 1: 800 pairs found; 400 exact-byte image matches and perfect semantic Dice. 400 original validation partition pairs rejected for dimension mismatch (1634x1634 vs 1940x1940). 15 REFUGE reversals supported; 26 total. 1,416 disc and 1,190 cup targets verified; 404 unresolved. Mirror provenance unauthenticated, training unauthorized.

- [A3.8.1](../experiments/v45_a3_8_1_alignment/README.md) and [A3.8.2](../experiments/v45_a3_8_2_identity/README.md): no additional identities; controls passed in A3.8.2. Conservative coverage 1,416 discs and 1,190 cups over 1,820 records.
- [A4.1](../experiments/v45_a4_1_matched_supervision/README.md): restricted matched H/C training in progress, logged H checkpoint 4,560 attempts. Interim source-validation evidence only.

Historical validity counts describe decoded targets before semantic verification. Clinical diagnoses, patient grouping and official mirror provenance remain unverified. Dataset permissions required; no automatic training authorization.
