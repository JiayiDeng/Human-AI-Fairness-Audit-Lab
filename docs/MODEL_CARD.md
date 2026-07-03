# Model Card

## Purpose

The models are synthetic scoring fixtures for an audit demonstration, not hiring products.

## Feature Manifest

V1 uses job-relevant features plus synthetic proxy fixtures. V2 uses job-relevant features and excludes audit-only and identity-adjacent proxy fields.

## Excluded Fields

Gender group, race/ethnicity group, age band, and intersection group are excluded from model features.

## Versions and Training Procedure

Both versions use deterministic scikit-learn logistic scoring on synthetic labels. V1 receives transparent proxy offsets. V2 removes those offsets and uses milder missing-data handling.

## Performance

| decision_mode           | model_version   |   accuracy |   roc_auc |   brier_score |
|:------------------------|:----------------|-----------:|----------:|--------------:|
| human_only              | not_applicable  |   0.658333 |  0.713223 |      0.215053 |
| model_only_v1_baseline  | v1_baseline     |   0.66     |  0.730123 |      0.208403 |
| assisted_v1_baseline    | v1_baseline     |   0.67     |  0.729758 |      0.208952 |
| model_only_v2_mitigated | v2_mitigated    |   0.671667 |  0.736932 |      0.206175 |
| assisted_v2_mitigated   | v2_mitigated    |   0.667083 |  0.724779 |      0.210649 |

## Subgroup Behavior

The largest supported v1 intersectional TPR difference is -19.3% for Nonbinary x White relative to Man x White.

## Calibration

Overall expected calibration error changes from 0.029 in v1 to 0.025 in v2.

## Counterfactual Results

Recommendation flips change from 9.6% in v1 to 0.0% in v2.

## Limitations and Monitoring

The models are synthetic and do not establish real-world validity, causation, legal compliance, or fairness. Monitoring checks are configurable governance controls.
