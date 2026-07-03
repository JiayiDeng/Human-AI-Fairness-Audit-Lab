# Decision Log

## Synthetic-Only Boundary

Used deterministic synthetic data only. This protects privacy and keeps the repository public-demo safe.

## No Single Fairness Metric

No single metric is treated as definitive because selection rates, error rates, calibration, counterfactual consistency, workload, and uncertainty answer different audit questions.

## V1 Failure Mode

V1 intentionally includes identity-adjacent fixtures and harsher missing-data penalties to create an auditable failure mode.

## V2 Mitigation

V2 removes proxy fixtures and reduces missing-data sensitivity. It reduces counterfactual flips from 9.6% to 0.0% in the canonical synthetic artifacts.

## Four-Fifths Rule Treatment

The four-fifths ratio is displayed as a diagnostic screen only, never as a legal conclusion.

## Deployment Decision

The repository is prepared for Streamlit Community Cloud. No live URL is recorded unless verified after deployment.
