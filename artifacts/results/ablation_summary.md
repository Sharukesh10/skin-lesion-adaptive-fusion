# Ablation summary (held-out lesion-level TEST set, full metadata)

| run | fusion | loss | masking | val_macro_f1 | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | macro_auc_ovr | mel_recall | mel_nv_error | bkl_nv_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image_only_ce | image_only | ce | no | 0.6800 | 0.8242 | 0.6409 | 0.7649 | 0.6409 | 0.6779 | 0.8154 | 0.9522 | 0.5030 | 0.0734 | 0.0512 |
| image_only_weighted_ce | image_only | weighted_ce | no | 0.7038 | 0.7936 | 0.7054 | 0.6808 | 0.7054 | 0.6835 | 0.7991 | 0.9605 | 0.6766 | 0.1025 | 0.0547 |
| concat_ce | concat | ce | yes | 0.6907 | 0.8276 | 0.7082 | 0.7263 | 0.7082 | 0.7038 | 0.8275 | 0.9660 | 0.5868 | 0.0786 | 0.0401 |
| concat_weighted_ce | concat | weighted_ce | yes | 0.6830 | 0.7497 | 0.7183 | 0.6719 | 0.7183 | 0.6780 | 0.7704 | 0.9545 | 0.7605 | 0.1580 | 0.0393 |
| adaptive_gated_ce | adaptive_gated | ce | yes | 0.6953 | 0.8409 | 0.7022 | 0.7538 | 0.7022 | 0.7110 | 0.8392 | 0.9681 | 0.6347 | 0.0726 | 0.0359 |
| adaptive_gated_weighted_ce | adaptive_gated | weighted_ce | yes | 0.6940 | 0.8083 | 0.7590 | 0.7024 | 0.7590 | 0.7205 | 0.8153 | 0.9631 | 0.7006 | 0.0956 | 0.0444 |

**Selected proposed model (by validation macro-F1):** `adaptive_gated_ce` -> `best_adaptive.pt`


## Robustness of the proposed model across metadata regimes (TEST)

| regime | macro_f1 | balanced_accuracy | mean_image_weight |
| --- | --- | --- | --- |
| Full metadata | 0.7110 | 0.7022 | 0.8521 |
| Partial: age only | 0.6973 | 0.6835 | 0.9454 |
| Partial: age missing | 0.7115 | 0.7012 | 0.9064 |
| Partial: sex missing | 0.7231 | 0.7074 | 0.8884 |
| Partial: location missing | 0.6924 | 0.6779 | 0.9053 |
| Image-only (all metadata missing) | 0.6890 | 0.6814 | 1.0000 |
| Reference: image-only baseline (image_only_weighted_ce) | 0.6835 | 0.7054 | 1.0000 |

## Efficiency benchmark (batch = 1)

| model | params (M) | checkpoint (MB) | CPU ms/img | GPU ms/img |
| --- | --- | --- | --- | --- |
| Proposed (efficientnet_b0 + adaptive gate) | 4.52 | 18.42 | 70.45 | 13.11 |
| Base-paper 3-CNN ensemble | 71.33 | 285.31 | 727.96 | 60.04 |

## MEL-NV and BKL-NV pairwise error audit (TEST, full metadata)

| run | pair | n_true_A | n_true_B | A->B | B->A | recall_A | recall_B | precision_A | pairwise_error_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image_only_ce | MEL vs NV | 167 | 1004 | 63 | 23 | 0.5030 | 0.9542 | 0.6462 | 0.0734 |
| image_only_ce | BKL vs NV | 167 | 1004 | 46 | 14 | 0.5150 | 0.9542 | 0.7288 | 0.0512 |
| image_only_weighted_ce | MEL vs NV | 167 | 1004 | 36 | 84 | 0.6766 | 0.8625 | 0.5022 | 0.1025 |
| image_only_weighted_ce | BKL vs NV | 167 | 1004 | 32 | 32 | 0.5329 | 0.8625 | 0.6544 | 0.0547 |
| concat_ce | MEL vs NV | 167 | 1004 | 44 | 48 | 0.5868 | 0.9213 | 0.5833 | 0.0786 |
| concat_ce | BKL vs NV | 167 | 1004 | 32 | 15 | 0.5629 | 0.9213 | 0.7769 | 0.0401 |
| concat_weighted_ce | MEL vs NV | 167 | 1004 | 23 | 162 | 0.7605 | 0.7849 | 0.3703 | 0.1580 |
| concat_weighted_ce | BKL vs NV | 167 | 1004 | 13 | 33 | 0.5090 | 0.7849 | 0.6343 | 0.0393 |
| adaptive_gated_ce | MEL vs NV | 167 | 1004 | 44 | 41 | 0.6347 | 0.9313 | 0.6235 | 0.0726 |
| adaptive_gated_ce | BKL vs NV | 167 | 1004 | 30 | 12 | 0.5868 | 0.9313 | 0.7903 | 0.0359 |
| adaptive_gated_weighted_ce | MEL vs NV | 167 | 1004 | 26 | 86 | 0.7006 | 0.8705 | 0.5000 | 0.0956 |
| adaptive_gated_weighted_ce | BKL vs NV | 167 | 1004 | 26 | 26 | 0.5449 | 0.8705 | 0.6894 | 0.0444 |
