# Research chronology and roadmap

## Completed or recorded
- V4: multi-scale segmentation, anatomical ROI, polar graph and staged fusion.
- V4.1–V4.3: sampler, containment, FFT features, checkpoint and autograd safeguards.
- V4.4: GPU preflight, visible training progress and heartbeat.
- V4.5: mask decoding and supervision audit, compact labels supported.
- Earlier V4.5 ORIGA result: global AUROC 0.762683; full AUROC 0.776465, AUPRC 0.492604. Different run from A1; descriptive comparison only.
- A1: ORIGA held-out, seed 2029, seven ablations; completed 2026-12-07 according to saved completion record.
- A2: CPU evidence audit, stable filename/label pairing and exploratory bootstrap comparisons; no retraining.

- A3: E/F CPU replay and 48 frozen interventions; 31,200 predictions, 650 ORIGA samples per condition. Completed.
- A3.1: independent metric/interval reproduction, paired DeLong/Holm (62 contrasts, 18 retained), weighted feature-norm and annotation-derived vCDR audits. Completed.

## Planned
- [ ] A3.2: C/G CPU frozen interventions (47 planned conditions, 30,550 expected rows); notebook and Python source archived; no execution results yet.
- [ ] A3.3: frozen feature probes trained on source training data, settings selected on source validation only; assess whether representation or fusion limits transfer. No ORIGA-based tuning.
- [ ] A4: matched adversarial-strength controls, including zero-weight and prototype-only factorial controls, deterministic seed reset and comparable stages.
- [ ] A5: pre-register source-only selection and matched three-domain, three-seed validation; confirm on data not used for development.
- [ ] V5.1: estimate anatomical reliability using source-only supervision and assess against mask quality and true vCDR.
- [ ] V5.2: compare anatomy-preserving reliability-aware fusion against existing gate and simple alternatives.
- [ ] V5.3: stress-test anatomical perturbations, image corruption, calibration and selective prediction.
- [ ] V5.4: independent external confirmation; patient grouping, dataset license and duplicate review.
- [ ] V5.5: manuscript and reproducibility package after evidence supports claims.

Proposed V5 title: Anatomy-Preserving and Reliability-Guided Feature Fusion for Cross-Domain Glaucoma Screening. This is a hypothesis, not an achieved result.

## Continue in a new session
Read the root README, A1 metrics, A2 audit, A3 results and A3.1 audit first. Run A3.2 using its dedicated notebook. Use the Drive folder `MyDrive/Glaucomma_RimGraphDG/rimgraph_ablation_v1/` and its original checkpoint/config/manifest files. Avoid reusing the same output folder for a changed scientific experiment. E/F results: `rimgraph_a3_v1_cf65803659aa/`; C/G results use separate `rimgraph_a3_2_v1_<signature>/` directories. Keep old results immutable and add new experiment folders, configs, commit IDs, seeds, integrity manifests and completion status.
