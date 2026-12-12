# Model Evaluation

_Generated 2026-12-12 18:19 UTC_

## Summary

| Task | Model | Samples | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| intent | svc | 3076 | 0.8683 | 0.8684 | 0.8684 |
| intent | logistic | 3076 | 0.8485 | 0.8484 | 0.8484 |
| priority | svc | 6000 | 0.9887 | 0.9885 | 0.9887 |
| priority | logistic | 6000 | 0.9772 | 0.9771 | 0.9772 |
| sentiment | svc | 3432 | 0.6967 | 0.6999 | 0.6973 |
| sentiment | logistic | 3432 | 0.7013 | 0.7042 | 0.7027 |

## Intent — SVC

- Accuracy: **0.8683**
- Macro F1: **0.8684**
- Weighted F1: **0.8684**

### Confidence

- Mean confidence: 0.7530
- Mean confidence (correct): 0.7925
- Mean confidence (incorrect): 0.4925

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 87.29% | 0.9277 |
| 0.7 | 71.65% | 0.9714 |
| 0.9 | 13.56% | 0.9928 |

### Most frequent confusions

| True label | Predicted label | Count |
| --- | --- | ---: |
| verify_my_identity | why_verify_identity | 10 |
| virtual_card_not_working | get_disposable_virtual_card | 9 |
| why_verify_identity | verify_my_identity | 8 |
| card_arrival | card_delivery_estimate | 7 |
| top_up_by_bank_transfer_charge | transfer_fee_charged | 5 |
| transfer_timing | balance_not_updated_after_bank_transfer | 5 |
| get_disposable_virtual_card | virtual_card_not_working | 4 |
| card_acceptance | card_not_working | 4 |
| top_up_by_cash_or_cheque | balance_not_updated_after_cheque_or_cash_deposit | 4 |
| pending_transfer | failed_transfer | 4 |

## Intent — LOGISTIC

- Accuracy: **0.8485**
- Macro F1: **0.8484**
- Weighted F1: **0.8484**

### Confidence

- Mean confidence: 0.5009
- Mean confidence (correct): 0.5433
- Mean confidence (incorrect): 0.2635

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 49.74% | 0.9660 |
| 0.7 | 26.37% | 0.9778 |
| 0.9 | 7.44% | 0.9869 |

### Most frequent confusions

| True label | Predicted label | Count |
| --- | --- | ---: |
| virtual_card_not_working | get_disposable_virtual_card | 17 |
| verify_my_identity | why_verify_identity | 14 |
| why_verify_identity | verify_my_identity | 7 |
| card_arrival | card_delivery_estimate | 6 |
| compromised_card | cash_withdrawal_not_recognised | 6 |
| request_refund | Refund_not_showing_up | 6 |
| transfer_timing | balance_not_updated_after_bank_transfer | 6 |
| virtual_card_not_working | getting_virtual_card | 5 |
| top_up_by_bank_transfer_charge | transfer_fee_charged | 5 |
| unable_to_verify_identity | verify_my_identity | 5 |

## Priority — SVC

- Accuracy: **0.9887**
- Macro F1: **0.9885**
- Weighted F1: **0.9887**

### Confidence

- Mean confidence: 0.9735
- Mean confidence (correct): 0.9752
- Mean confidence (incorrect): 0.8199

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 99.98% | 0.9887 |
| 0.7 | 98.10% | 0.9922 |
| 0.9 | 93.73% | 0.9941 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| low | 0.9900 | 0.9807 | 0.9853 | 1917 |
| medium | 0.9777 | 0.9899 | 0.9838 | 1989 |
| high | 0.9981 | 0.9947 | 0.9964 | 2094 |

## Priority — LOGISTIC

- Accuracy: **0.9772**
- Macro F1: **0.9771**
- Weighted F1: **0.9772**

### Confidence

- Mean confidence: 0.8398
- Mean confidence (correct): 0.8445
- Mean confidence (incorrect): 0.6373

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 98.42% | 0.9809 |
| 0.7 | 85.07% | 0.9916 |
| 0.9 | 39.50% | 0.9962 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| low | 0.9796 | 0.9765 | 0.9781 | 1917 |
| medium | 0.9584 | 0.9834 | 0.9707 | 1989 |
| high | 0.9937 | 0.9718 | 0.9826 | 2094 |

## Sentiment — SVC

- Accuracy: **0.6967**
- Macro F1: **0.6999**
- Weighted F1: **0.6973**

### Confidence

- Mean confidence: 0.6445
- Mean confidence (correct): 0.6751
- Mean confidence (incorrect): 0.5743

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 83.45% | 0.7458 |
| 0.7 | 35.08% | 0.8630 |
| 0.9 | 3.64% | 0.9920 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| negative | 0.6986 | 0.6602 | 0.6789 | 983 |
| neutral | 0.6432 | 0.6844 | 0.6631 | 1375 |
| positive | 0.7702 | 0.7458 | 0.7578 | 1074 |

## Sentiment — LOGISTIC

- Accuracy: **0.7013**
- Macro F1: **0.7042**
- Weighted F1: **0.7027**

### Confidence

- Mean confidence: 0.6331
- Mean confidence (correct): 0.6680
- Mean confidence (incorrect): 0.5511

| Threshold | Coverage | Accuracy |
| ---: | ---: | ---: |
| 0.5 | 77.13% | 0.7643 |
| 0.7 | 31.03% | 0.8892 |
| 0.9 | 8.80% | 0.9768 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| negative | 0.7283 | 0.6409 | 0.6818 | 983 |
| neutral | 0.6281 | 0.7418 | 0.6802 | 1375 |
| positive | 0.8028 | 0.7048 | 0.7506 | 1074 |
