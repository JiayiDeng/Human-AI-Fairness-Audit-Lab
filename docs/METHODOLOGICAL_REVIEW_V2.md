# Methodological Review V2

## Review Scope

This v2 release addresses training/evaluation leakage, counterfactual-test interpretation, workflow score semantics, override denominators, feature governance, uncertainty, monitoring, and deployment-readiness issues found in the independent methodological review.

## Leakage Fix

The repository now generates deterministic non-overlapping partitions with seed `20260703`: 6000 training rows, 2000 validation rows, 2400 held-out audit rows, and 800 shifted monitoring rows. Model fitting is restricted to `data_partition == "training"`; audit and monitoring frames are scored with the frozen training-fit models.

## Counterfactual Interpretation

The former counterfactual fixture suite is labeled as Direct-input invariance regression tests. V2 direct zero flips are a design regression property because the tested proxy fixtures are excluded from v2 direct scoring. They are not a broad fairness proof.

The new End-to-end extraction sensitivity tests keep latent job qualifications and synthetic outcomes fixed while alternative document fixtures can change observed rubric/completeness fields through a deterministic extraction layer. These results are reported separately from direct-input invariance.

## Workflow Score Semantics

Model-only rows retain probabilistic score metrics such as AUC, log loss, Brier score, and calibration. Human-only and AI-assisted final policy decisions report decision metrics and workflow metrics, while probability metrics are intentionally `NA` unless a defensible probability score exists for that decision.

## Override Denominators

Workflow artifacts include `override_rate_all_cases`, `appropriate_override_rate_all_cases`, `harmful_override_rate_all_cases`, `appropriate_share_among_overrides`, `harmful_share_among_overrides`, `net_corrections_per_100_cases`, `high_confidence_disagreement_count`, and `incorrect_model_acceptance_among_high_confidence_disagreements`.

## Feature and Criterion Governance

The synthetic criterion uses latent job-performance signals, experience/certification, and deterministic random noise. V2 scoring excludes protected/audit fields, identity-adjacent proxy fixtures, `career_gap_months`, and `resume_completeness`. Age band may correlate with experience in the generator; this is a construct-validity caveat rather than a claim about real age effects.

## Headline Synthetic Findings

- Model v1 AUC: 0.736.
- Model v2 AUC: 0.746.
- Supported v1 max-min TPR gap: 22.6%.
- Supported v2 max-min TPR gap: 12.6%.
- V1-minus-v2 supported TPR gap change with bootstrap interval: 10.1% (-2.3%, 14.9%).
- Direct-input flips: 7.3% in v1 and 0.0% in v2.
- End-to-end extraction-sensitivity flips: 11.0% in v1 and 1.1% in v2.

## Responsible-Use Boundary

These are synthetic diagnostic findings. They do not establish real-world discrimination, legal compliance, causation, or protected-characteristic inference.
