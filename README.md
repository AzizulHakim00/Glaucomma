# Glaucomma — RimGraph-DG

Anatomy-guided retinal rim graph learning for cross-dataset glaucoma screening from fundus images.

**Research status (2026-12-07):** V4.5 A–G ORIGA pilot completed; CPU evidence audit completed. V5 is proposed, not trained. Research use only; not a clinically validated screening device.

## Start here

- [Research overview, objectives and methodology](docs/RESEARCH_OVERVIEW.md)
- [Research chronology and next experiments](docs/RESEARCH_ROADMAP.md)
- [A1: completed seven-model ORIGA pilot](experiments/v45_a1_origa/README.md)
- [A2: repaired statistics and gate audit](experiments/v45_a2_audit/README.md)
- [A3: frozen-model intervention protocol](experiments/v45_a3_interventions/README.md)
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

## Repository layout

Existing root notebooks, runner parts, patches and tests remain unchanged. New work is organized under docs/, notebooks/, and experiments/. The original V4.5 source is pinned at `d71c11be1a13a25ed0352cdde01453c17b234429`.

No fundus images, raw patient-level predictions, private absolute paths, or multi-GB model checkpoints are newly published in this research archive. Keep the original Drive artifacts and dataset licenses. The public CSVs are aggregate evidence; they cannot independently reproduce prediction-level statistics without the private evidence archive.

## Next action

A3: checkpoint replay and frozen branch interventions, with strict replay parity and stable image identities. Do not launch 63 training runs until the mechanism and matched controls have been audited.
