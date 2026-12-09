# A4.1 — Matched anatomical supervision (interim)

**In progress; supplied console snapshot 2026-12-10 Asia/Dhaka.** Run ID rimgraph_a4_1_v1_matched_supervision_9780683bc6d0. This is log-derived evidence, not a final result or verified model checkpoint.

Fixed design: H historical versus C corrected anatomical decoding; same Model E, shared initialization, seed 2029, 320px, batch 2, accumulation 2, matched eligibility and schedules, 30 epochs each. Stages global_seg 1–5, anatomy 6–10, full 11–30. Primary pooled source-validation AUROC contrast at epoch 30; common corrected validation targets. No early stopping or ORIGA selection; final ORIGA classification exploratory only. No domain/prototype objectives. 1,456 train/364 validation; 1,128/288 verified discs; 940/250 cups/vCDR. 21 training decoder reversals; 5 validation.

## Execution snapshot

56 pinned artifacts and seven source patches reported passed; 1,820/1,820 inputs processed. Tesla T4, Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, cuDNN 92801, timm 1.0.31. Resume H epoch 2 microbatch 472 attempt 600. Latest logged checkpoint H epoch 13 microbatch 384, 4,560 attempts (41.7582% H; 20.8791% overall). Latest printed H epoch 13 microbatch 464, 4,600 attempts (21.0623% overall). 12 full H epochs; C not observed starting. 17,280 remaining from logged checkpoint; 40 printed attempts may be replayed. Actual Drive checkpoint hashes not independently verified. Seven cumulative AMP skips; attempts are not necessarily successful updates. CUDA grid_sampler_2d_backward nondeterminism warning is nonfatal.

## Interim findings

Epochs 2–12 explicitly recorded, epoch 1 metrics absent. Loss 0.9392759464 to 0.2576554570 (72.57% reduction, stage-dependent objective). Validation AUROC 0.7695501730 to 0.8062283737; AUPRC 0.5008390488 to 0.5400063596; disc Dice 0.9088535039 to 0.9348336775; cup Dice 0.7979282922 to 0.8337493586; vCDR MAE 0.0774653512 to 0.0664035459. Best observed AUROC 0.8174394464 E9, AUPRC 0.5653085193 E11, disc Dice 0.9365772135 E11, cup Dice 0.8392321895 E9, vCDR MAE 0.0641125538 E10. Descriptive source-validation trends only, no corrected-supervision effect established. Fluctuations warrant monitoring, not proof of overfitting. Do not retrospectively select best epoch or alter fixed schedule.

Resume the original A4.1 notebook on matching runtime, unchanged settings and RESUME=True; acknowledge restricted protocol only if dataset use permitted. Expected resume H epoch 13 microbatch 384 attempts 4560 if no later valid checkpoint. Compare H/C after both complete; check actual schedules, initialization, eligibility and AMP skips. Keep private checkpoint bytes and individual predictions in Drive. Original A4.1 runner not present in current uploads; no replacement runner committed. One seed, unknown patient independence, unauthenticated reference mirror, repeated ORIGA exploration; no causal or clinical claims.

[Observed epoch history](interim_history_H.csv) · [Coverage](coverage.csv) · [Snapshot](status.json)

Private input log SHA-256: 971cdece989c7cdd6591decd10df6ed3846042e763951d3938817d01c49fa168
