# Model Card

## Purpose

The models are synthetic scoring fixtures for an audit demonstration, not hiring products.

## Feature Manifest

V1 uses job-relevant features plus synthetic proxy fixtures. V2 uses a restricted job-evidence feature set and excludes audit-only fields, identity-adjacent proxy fields, `career_gap_months`, and `resume_completeness`.

## Excluded Fields

Gender group, race/ethnicity group, age band, intersection group, name-style fixtures, pronoun fixtures, school-tier proxy, application channel, career-gap phrasing, career-gap months, and resume completeness are excluded from v2 scoring.

## Versions and Training Procedure

Both versions use deterministic scikit-learn logistic scoring on synthetic labels. The models are fit only on the 6000-row training partition. Validation is reserved for calibration/policy development, and headline metrics come from the 2400-row held-out audit partition. V1 receives transparent proxy offsets. V2 removes those offsets and direct problematic context features.

## Performance

| decision_mode           | model_version   |   accuracy |   roc_auc |   brier_score |
|:------------------------|:----------------|-----------:|----------:|--------------:|
| model_only_v1_baseline  | v1_baseline     |   0.685833 |  0.735703 |      0.204917 |
| model_only_v2_mitigated | v2_mitigated    |   0.689167 |  0.746446 |      0.201365 |

## Subgroup Behavior

The supported v1 intersectional max-min TPR gap is 22.6% from Woman x Hispanic_or_Latino to Woman x Multiracial_or_Other.

## Calibration

Overall expected calibration error changes from 0.022 in v1 to 0.028 in v2.

## Counterfactual Results

Direct-input recommendation flips change from 7.3% in v1 to 0.0% in v2. End-to-end extraction-sensitivity flips are reported separately: 11.0% in v1 and 1.1% in v2.

## Limitations and Monitoring

The models are synthetic and do not establish real-world validity, causation, legal compliance, or fairness. Monitoring checks are configurable governance controls.
