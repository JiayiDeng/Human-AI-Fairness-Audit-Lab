# Fairness Test Plan

## Decision Context

Synthetic review of applicants for a fictional analytical role.

## Stakeholders

Fictional audit owner, model owner, reviewer lead, governance reviewer, and affected-candidate advocate role.

## Intended and Prohibited Use

Intended for education and portfolio demonstration. Prohibited for real hiring, legal certification, or real applicant ranking.

## Hypotheses and Risks

V1 may show proxy sensitivity, calibration differences, error-rate gaps, and automation-bias risk in assisted review.

## Evaluation Units

Applicant-level synthetic records and model-version-level workflow decisions.

## Partitions

Models are fit on the training partition only. Validation supports calibration and policy review. Headline findings use the held-out audit partition. Monitoring uses a shifted synthetic batch scored with the frozen training-fit models.

## Metrics and Rationale

Selection rate, accuracy, precision, TPR, FPR, FNR, model-only calibration, direct-input counterfactual flips, end-to-end extraction-sensitivity flips, overrides, escalation, and review-time proxy are used because they distinguish outcome disparity, error disparity, score meaning, and workflow behavior.

## Reference Groups

Default reference group is the group with the highest selection rate in the selected context.

## Intersectional Strategy

Primary intersections are `gender_group x race_ethnicity_group`; support warnings apply when `n < 50` or positives `< 20`.

## Uncertainty

Deterministic stratified bootstrap intervals are generated for key gaps.

## Qualitative Evidence

This demo does not include real qualitative evidence; a real audit would add structured reviewer and candidate research.

## Thresholds as Governance Choices

Monitoring thresholds are configurable project controls, not universal scientific or legal standards.

## Limitations

Synthetic results do not establish causation, discrimination, compliance, or real-world group behavior.

## Escalation and Decision Process

Uncertain scores, large reviewer/model disagreements, and monitoring warnings trigger review in the fictional governance process.
