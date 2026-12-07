# Glaucomma — RimGraph-DG

Anatomy-guided retinal rim graph learning for cross-dataset glaucoma screening from fundus images.

**Research status (2026-12-08):** A1–A2 and A3 E/F frozen interventions with A3.1 audit completed; A3.2 C/G CPU notebook ready, execution pending. V5 is proposed, not trained. Research use only; not a clinically validated screening device.

## Start here

- [Research overview, objectives and methodology](docs/RESEARCH_OVERVIEW.md)
- [Research chronology and next experiments](docs/RESEARCH_ROADMAP.md)
- [A1: completed seven-model ORIGA pilot](experiments/v45_a1_origa/README.md)
- [A2: repaired statistics and gate audit](experiments/v45_a2_audit/README.md)
- [A3: completed E/F frozen interventions](experiments/v45_a3_interventions/README.md)
- [A3.1: corrected statistical and anatomical audit](experiments/v45_a3_1_audit/README.md)
- [A3.2: C/G extension — ready to run](experiments/v45_a3_2_cg/README.md)
- [A3.2 single-cell CPU notebook](notebooks/Glaucomma_V45_A3_2_CPU_Single_Cell.ipynb)
- [Original single-cell A–G runner](notebooks/v45_ablation_single_cell.py) (archived copy; see run notes)
- [Legacy V4 documentation](docs/LEGACY_V4_README.md)

## Latest measured results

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

## Next action

A3.2: run C/G frozen interventions on CPU with the existing Drive checkpoints, verify replay and cross-run provenance, and upload the lightweight result archive. A3.3: source-only frozen feature probes. Then plan matched A4/A5 training and V5. Do not launch 63 training runs yet.
