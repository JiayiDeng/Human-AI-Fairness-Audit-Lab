# Human-AI Fairness Audit Lab

A reproducible audit of a synthetic AI-assisted candidate-review workflow.

**Synthetic-data/non-hiring disclosure:** This demonstration uses synthetic applicants and simulated model/reviewer decisions. It is an evaluation and research tool, not a hiring recommendation system. Statistical disparities are diagnostic signals and do not by themselves establish causation, discrimination, or legal compliance.

**Live demo:** https://human-ai-fairness-audit-lab.streamlit.app/

## Headline Synthetic Findings

- Model v1 AUC is 0.736; model v2 AUC is 0.746 on the held-out synthetic audit batch of 2400 applicants.
- The supported v1 intersectional max-min TPR gap is 22.6% from Woman x Hispanic_or_Latino to Woman x Multiracial_or_Other.
- Direct-input counterfactual recommendation flips are 7.3% in v1 and 0.0% in v2. End-to-end extraction-sensitivity flips are 11.0% in v1 and 1.1% in v2.

## App Preview

![Executive summary screenshot](artifacts/figures/app_executive_summary.png)

## Three-Minute Tour

1. Start with the executive summary for the disclosure, top findings, and recommendations.
2. Open Data and Decision Context to inspect the synthetic schema and feature manifest.
3. Review Subgroup Audit and Calibration and Thresholds for metric tradeoffs.
4. Check Counterfactual Tests and Human-AI Workflow for stress tests and oversight risks.
5. Finish with Monitoring and Mitigations for regression controls and deployment readiness.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/build_artifacts.py
python -m pytest -q
ruff check .
ruff format --check .
python scripts/validate_artifacts.py
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`.

## Architecture

```mermaid
flowchart LR
  A["Synthetic applicant generator"] --> B["Training/validation/audit/monitoring partitions"]
  B --> C["Training-only model fit"]
  C --> D["Held-out scoring and workflow simulation"]
  D --> E["Offline artifact builder"]
  E --> F["Streamlit audit lab"]
  E --> G["Docs and scorecards"]
  D --> H["Tests and DuckDB validation"]
```

## Methods Overview

The project computes model-only performance, workflow decision metrics, subgroup and intersectional diagnostics, deterministic bootstrap intervals, calibration, threshold tradeoffs, direct-input invariance tests, end-to-end extraction-sensitivity tests, human override quality, and monitoring regression checks. The four-fifths ratio is shown only as a diagnostic screen, not as a legal conclusion.

## Documentation

- [Fairness test plan](docs/FAIRNESS_TEST_PLAN.md)
- [Dataset card](docs/DATASET_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Audit report](docs/AUDIT_REPORT.md)
- [Monitoring plan](docs/MONITORING_PLAN.md)
- [Decision log](docs/DECISION_LOG.md)
- [Limitations](docs/LIMITATIONS.md)
- [Three-minute demo](docs/THREE_MINUTE_DEMO.md)
- [Methodological review v2](docs/METHODOLOGICAL_REVIEW_V2.md)

## Responsible Use

Do not use this repository to rank, screen, or make decisions about real people. Do not upload real resumes, applicant data, employee data, confidential client material, or secrets. Synthetic disparities in this demo are diagnostic examples only.

## Streamlit Community Cloud Deployment

This repository is configured for Streamlit Community Cloud with `app.py` as the entry point and no required secrets. To redeploy, connect the GitHub repository, keep the entry point as `app.py`, leave secrets empty, and verify every page loads from committed artifacts.
