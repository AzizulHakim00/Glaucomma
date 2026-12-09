# Evidence catalog

Private archives are kept outside public GitHub. Full audit ZIPs contain reproducible audit code and more detailed numerical tables; the GitHub tables are aggregate excerpts. Preserve the originals and verify SHA-256 before using them. Do not publish individual predictions, patient records, retinal images, masks, feature caches, or checkpoints without appropriate permission.

| Stage | Evidence archive | SHA-256 |
|---|---|---|
| A1 | rimgraph_ablation_v1_LIGHTWEIGHT_EVIDENCE.zip | 6f9bae0c3f73536b40bec568cc7edc813b65aa2afaf819f499c18d8bdad2097d |
| A3 | rimgraph_a3_v1_cf65803659aa_LIGHTWEIGHT.zip | 3df0a4626d9e9f53ed90aceaf3477edba02c4749fc9d02e221a6c8b511e3c611 |
| A3.2 | rimgraph_a3_2_v1_ffd5b57c2955_LIGHTWEIGHT.zip | aed9f2e3d6e85bc9747baa18907f8306c3d19d6a2d3fbbfbd1af72537515524c |
| A3.3 | rimgraph_a3_3_v1_acee4fad6a1b_C-E-F-G_LIGHTWEIGHT (1).zip | 7393af3a913d3de993541954c6f73c71622bba0a5a8781eb36ddc5f05d3ce4fb |
| A3.4 | rimgraph_a3_4_v1_9732ddef9678_C-E-F-G_LIGHTWEIGHT.zip | 12e697fdad273546b7ec13ad3256cd1182d945f1959fd90e697bbee4253691b4 |
| A3.5 | rimgraph_a3_5_v1_d33a6b14f272_C-E-F-G_LIGHTWEIGHT.zip | 1d1ccfcd3565d364a76d7fa9c9cfa0d250eb18fb6b527e3143509a1b2990acae |
| A3.6 | rimgraph_a3_6_v1_6b6202fc742a_LIGHTWEIGHT.zip | d42924fe03ecea5f07ee0b39dcb3e9ad1ac2dd4fc430d7a4bc73ed6ad3724fdb |
| A3.7 | rimgraph_a3_7_v1_c19a58ceb4f5_LIGHTWEIGHT.zip | b4d189a44b7ce7da6e4a018fee02d3c90fe9d180c57468f2141245e825c3efe0 |
| A3.8 | rimgraph_a3_8_v2_auto_reference_407591034fb2_LIGHTWEIGHT.zip | 9982f4751ef761f1da0eea208a5a2bf99e1a6fb25a92a7de174a562ed06fa805 |
| A3.8.1 | rimgraph_a3_8_1_v1_image_alignment_b67d188653ee_LIGHTWEIGHT.zip | f1ba8a256418c7b17b204045d36726b355968139460bab142f41e1699d9127f4 |
| A3.8.2 | rimgraph_a3_8_2_v1_cross_identity_5cfd1195912f_LIGHTWEIGHT.zip | 1abab6b36d4a79cc7d9cf7c1c60feff56d346e877160d21bf2e96ba2cbf73504 |
| A4.1 interim | Pasted markdown(1).md (private log, not final ZIP) | 971cdece989c7cdd6591decd10df6ed3846042e763951d3938817d01c49fa168 |

## Aggregate table provenance

A3.2 origa_auroc.csv: pivot of combined_intervention_summary.csv; A3.3 origa_auroc.csv: probe_summary.csv filtered to test/ORIGA; A3.4 origa_auroc.csv: summary.csv filtered to test/ORIGA; source_locked_choices.csv: corresponding audited table rounded to six decimals; A3.5 structural_auroc.csv: structural_probe_metrics.csv filtered to all-cup subset, G1020 and REFUGE; A3.6 measurement_auroc.csv: measurement_reproduction.csv selected columns; A3.7 and A3.8 coverage and partition tables: corresponding audit tables. Blank cells mean inactive branches, not zero. Full source data and independent audit code remain in private archives.

A3.8.1–A3.8.2 aggregate excerpts checked against uploaded ZIPs and pinned hashes. A4.1 interim_history_H.csv transcribes explicit log rows 2–12; not the original history file. No model weights or final A4.1 evidence supplied.
