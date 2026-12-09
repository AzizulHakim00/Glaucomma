# Glaucomma — RimGraph-DG

Anatomy-guided retinal rim graph learning for cross-dataset glaucoma screening from fundus images.

**Research status (2026-12-10):** A1–A3.8.2 complete and audited; unresolved reference identities retained. A4.1 matched training in progress: H 12 complete epochs, logged checkpoint 4,560/21,840 attempts (20.88% combined), C pending. V5 proposed, not trained. Research only.

## Start here

- [Research overview, objectives and methodology](docs/RESEARCH_OVERVIEW.md)
- [Research chronology and next experiments](docs/RESEARCH_ROADMAP.md)
- [A1: completed seven-model ORIGA pilot](experiments/v45_a1_origa/README.md)
- [A2: repaired statistics and gate audit](experiments/v45_a2_audit/README.md)
- [A3: completed E/F frozen interventions](experiments/v45_a3_interventions/README.md)
- [A3.1: corrected statistical and anatomical audit](experiments/v45_a3_1_audit/README.md)
- [A3.2: C/G extension — completed and audited](experiments/v45_a3_2_cg/README.md)
- [A3.2 single-cell CPU notebook](notebooks/Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb)
- [Original single-cell A–G runner](notebooks/v45_ablation_single_cell.py) (archived copy; see run notes)
- [Legacy V4 documentation](docs/LEGACY_V4_README.md)

## A1 historical measured results

Training/validation: G1020 + REFUGE. External test: ORIGA, 650 images. Seed 2029; seven models, not the nine-fold/seed multi-domain confirmation experiment.

| ID | Model | AUROC | AUPRC |
|---|---|---:|---:|
| A | Global baseline | 0.7522 | 0.5195 |
| B | Segmentation | 0.7731 | 0.5414 |
| C | ROI + vCDR | 0.7771 | 0.5626 |
| D | Sector features | 0.7694 | 0.5358 |
| E | Graph-inclusive fusion | **0.7992** | **0.5774** |
| F | E + adversarial objective | 0.7206 | 0.4562 |
| G | F + prototype objective | 0.7416 | 0.5074 |

A2 repaired the two path-based pairing failures. A vs E: AUROC difference +0.04694, unadjusted paired 95% CI [0.01339, 0.08089]. E vs F: −0.07860, CI [−0.10714, −0.05061]. Model F assigns 99.974% mean gate weight to global features. This is an association, not a demonstrated causal mechanism. E is the development reference, not a selected clinical model.

## A3 / A3.1 findings

CPU inference reproduced the original E/F AUROC and AUPRC exactly on 650 ORIGA images. All 48 model-condition rows (31,200 predictions) were independently recalculated from the private archive. No new deep-learning training.

| Intervention | E AUROC | F AUROC |
|---|---:|---:|
| Original | 0.7992 | 0.7206 |
| Global only | 0.7752 | 0.7206 |
| Anatomy only (renormalized) | 0.7743 | 0.2871 |
| Anatomy only (uniform) | 0.6035 | 0.6926 |
| Remove graph | 0.8029 | 0.7206 |
| Remove ROI | 0.7726 | 0.7206 |
| Remove structure | 0.7929 | 0.7206 |
| Uniform active fusion | 0.7578 | 0.6971 |

Paired DeLong with Holm adjustment across 62 post-hoc AUROC contrasts retains 18 at adjusted p < 0.05. E global-only, ROI removal and structural removal reduce AUROC. Graph removal is inconclusive after correction (adjusted p=0.067965); do not claim a graph-specific benefit or eliminate graph attention on this basis. E/F anatomical weighted-norm shares are 24.855% and 0.01348%, respectively. E/F global-only discrimination differs by about 5.46 pp, so collapse alone cannot explain all negative transfer.

Adaptive gates amplify predicted-mask perturbations. E adaptive cup dilation r1 yields exploratory AUROC 0.8233 but worsens annotation-derived mask vCDR MAE and specificity at the fixed threshold (0.2261 versus 0.5373); sensitivity at 95% specificity remains 0.2738. Do not select this artificial intervention as a final model. Class-dependent vCDR underestimation motivates consistent anatomy measurement and reliability supervision.

## Repository layout

Existing root notebooks, runner parts, patches and tests remain unchanged. New work is organized under docs/, notebooks/, and experiments/. The original V4.5 source is pinned at `d71c11be1a13a25ed0352cdde01453c17b234429`.

No fundus images, raw patient-level predictions, private absolute paths, or multi-GB model checkpoints are newly published in this research archive. Keep the original Drive artifacts and dataset licenses. The public CSVs are aggregate evidence; they cannot independently reproduce prediction-level statistics without the private evidence archive.

## Latest experiments and next action

- [A3.2 — Combined frozen interventions](experiments/v45_a3_2_cg/README.md) — Complete; independently audited.
- [A3.3 — Frozen feature probes](experiments/v45_a3_3_probes/README.md) — Complete; independently audited.
- [A3.4 — Structural-prior decision fusion](experiments/v45_a3_4_decision_fusion/README.md) — Complete; independently audited.
- [A3.5 — Source-domain failure analysis](experiments/v45_a3_5_domain_failure/README.md) — Complete; independently audited.
- [A3.6 — Ground-truth consistency audit](experiments/v45_a3_6_ground_truth/README.md) — Complete; independently audited.
- [A3.7 — G1020 semantic verification](experiments/v45_a3_7_semantic/README.md) — Complete; independently audited.
- [A3.8 — Exact-reference REFUGE verification](experiments/v45_a3_8_refuge/README.md) — Complete with unresolved references; independently audited.
- [A3.8.1 — Resolution-aware reference alignment](experiments/v45_a3_8_1_alignment/README.md) — Complete; no additional identities.
- [A3.8.2 — Cross-distribution identity audit](experiments/v45_a3_8_2_identity/README.md) — Complete; controls passed, no new matches.
- [A4.1 — Matched supervision interim](experiments/v45_a4_1_matched_supervision/README.md) — In progress.

A3.8–A3.8.2 final coverage: 1,416 discs, 1,190 cups/vCDR, 26 supported reversals, 404 unresolved discs. Resume original A4.1 notebook after confirming permissions. [Interim training report](experiments/v45_a4_1_matched_supervision/README.md); no final comparison yet.

[Evidence catalog and private archive checksums](docs/EVIDENCE_CATALOG.md). [Updated roadmap](docs/RESEARCH_ROADMAP.md). [Notebook index](notebooks/README.md).
