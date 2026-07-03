# Decision Log

## Synthetic-Only Boundary

Used deterministic synthetic data only. This protects privacy and keeps the repository public-demo safe.

## No Single Fairness Metric

No single metric is treated as definitive because selection rates, error rates, calibration, counterfactual consistency, workload, and uncertainty answer different audit questions.

## V1 Failure Mode

V1 intentionally includes identity-adjacent fixtures and harsher missing-data penalties to create an auditable failure mode.

## V2 Mitigation

V2 removes proxy fixtures and problematic context fields from direct scoring. It reduces direct-input counterfactual flips from 7.3% to 0.0% in the canonical synthetic artifacts. End-to-end extraction-sensitivity flips are intentionally reported separately because observed evidence can change even when latent qualifications are fixed.

## Four-Fifths Rule Treatment

The four-fifths ratio is displayed as a diagnostic screen only, never as a legal conclusion.

## Deployment Decision

The configured Streamlit Community Cloud URL is https://human-ai-fairness-audit-lab.streamlit.app/. Deployment verification must be recorded separately when external authentication is available.
