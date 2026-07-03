# Monitoring Plan

## Metrics

Population drift, missingness, outcome prevalence, selection rate, performance, subgroup gaps, calibration, counterfactual flip rate, override patterns, escalation rate, and support sufficiency.

Direct-input counterfactual regression checks and end-to-end extraction-sensitivity checks are monitored separately.

## Cadence

Monthly synthetic batch review in this demo; before/after every material model or workflow change.

## Configurable Thresholds

- `accuracy_degradation`: 0.03
- `tpr_gap_increase`: 0.05
- `brier_degradation`: 0.02
- `counterfactual_flip_rate_increase`: 0.02
- `missingness_increase`: 0.06
- `population_share_shift`: 0.08
- `outcome_prevalence_shift`: 0.06
- `selection_rate_shift`: 0.06
- `override_rate_shift`: 0.04
- `escalation_rate_shift`: 0.08
- `feature_mean_shift_sd`: 0.25
- `min_group_n`: 50

## Sample-Size Controls

Warn when subgroup `n < 50` or positive synthetic outcomes `< 20`.

## Fictional Owners

Audit owner, model owner, reviewer operations owner, and governance reviewer.

## Escalation

Warnings trigger root-cause review, artifact refresh, and decision-log entry before promotion.

## Versioning

Every model and artifact batch records a version label and deterministic seed.

## Response Procedure

Pause promotion, inspect subgroup and counterfactual diagnostics, evaluate mitigation tradeoffs, document the decision, and monitor the next batch.

## Audit Log Expectations

Record commands run, data version, model version, thresholds, findings, decisions, and unresolved risks.
