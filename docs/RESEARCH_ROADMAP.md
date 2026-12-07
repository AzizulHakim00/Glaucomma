# Research chronology and roadmap

## Completed or recorded
- V4: multi-scale segmentation, anatomical ROI, polar graph and staged fusion.
- V4.1–V4.3: sampler, containment, FFT features, checkpoint and autograd safeguards.
- V4.4: GPU preflight, visible training progress and heartbeat.
- V4.5: mask decoding and supervision audit, compact labels supported.
- Earlier V4.5 ORIGA result: global AUROC 0.762683; full AUROC 0.776465, AUPRC 0.492604. Different run from A1; descriptive comparison only.
- A1: ORIGA held-out, seed 2029, seven ablations; completed 2026-12-07 according to saved completion record.
- A2: CPU evidence audit, stable filename/label pairing and exploratory bootstrap comparisons; no retraining.

## Planned
- [ ] A3: frozen-model branch interventions with reproduction gate.
- [ ] A4: matched adversarial-strength controls, including zero-weight and prototype-only factorial controls, deterministic seed reset and comparable stages.
- [ ] A5: pre-register source-only selection and matched three-domain, three-seed validation; confirm on data not used for development.
- [ ] V5.1: estimate anatomical reliability using source-only supervision and assess against mask quality and true vCDR.
- [ ] V5.2: compare anatomy-preserving reliability-aware fusion against existing gate and simple alternatives.
- [ ] V5.3: stress-test anatomical perturbations, image corruption, calibration and selective prediction.
- [ ] V5.4: independent external confirmation; patient grouping, dataset license and duplicate review.
- [ ] V5.5: manuscript and reproducibility package after evidence supports claims.

Proposed V5 title: Anatomy-Preserving and Reliability-Guided Feature Fusion for Cross-Domain Glaucoma Screening. This is a hypothesis, not an achieved result.

## Continue in a new session
Read the root README, A1 metrics and A2 audit first. Use the Drive folder `MyDrive/Glaucomma_RimGraphDG/rimgraph_ablation_v1/` and its original checkpoint/config/manifest files. Avoid reusing the same output folder for a changed scientific experiment. Keep old results immutable and add new experiment folders, configs, commit IDs, seeds, integrity manifests and completion status.
