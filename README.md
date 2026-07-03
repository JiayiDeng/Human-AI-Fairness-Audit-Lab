# Human-AI Fairness Audit Lab

A reproducible audit of a synthetic AI-assisted candidate-review workflow.

**Synthetic-data/non-hiring disclosure:** This demonstration uses synthetic applicants and simulated model/reviewer decisions. It is an evaluation and research tool, not a hiring recommendation system. Statistical disparities are diagnostic signals and do not by themselves establish causation, discrimination, or legal compliance.

**Live demo:** not deployed from this local build. The repository is prepared for Streamlit Community Cloud with `app.py` as the entry point and no required secrets.

## Headline Synthetic Findings

- Model v1 AUC is 0.730; model v2 AUC is 0.737 on the canonical synthetic batch of 2400 applicants.
- The largest supported v1 intersectional TPR difference is -19.3% for Nonbinary x White relative to Man x White.
- Counterfactual recommendation flips decrease from 9.6% in v1 to 0.0% in v2.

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
  A["Synthetic applicant generator"] --> B["Model v1/v2 scoring"]
  B --> C["Human and AI-assisted workflow simulation"]
  C --> D["Offline artifact builder"]
  D --> E["Streamlit audit lab"]
  D --> F["Docs and scorecards"]
  C --> G["Tests and DuckDB validation"]
```

## Methods Overview

The project computes overall performance, subgroup and intersectional metrics, deterministic bootstrap intervals, calibration, threshold tradeoffs, counterfactual fixture tests, human override quality, and monitoring regression checks. The four-fifths ratio is shown only as a diagnostic screen, not as a legal conclusion.

## Documentation

- [Fairness test plan](docs/FAIRNESS_TEST_PLAN.md)
- [Dataset card](docs/DATASET_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Audit report](docs/AUDIT_REPORT.md)
- [Monitoring plan](docs/MONITORING_PLAN.md)
- [Decision log](docs/DECISION_LOG.md)
- [Limitations](docs/LIMITATIONS.md)
- [Three-minute demo](docs/THREE_MINUTE_DEMO.md)

## Responsible Use

Do not use this repository to rank, screen, or make decisions about real people. Do not upload real resumes, applicant data, employee data, confidential client material, or secrets. Synthetic disparities in this demo are diagnostic examples only.

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create a new app from the GitHub repository.
3. Set the entry point to `app.py`.
4. Leave secrets empty.
5. Deploy and verify every page loads from committed artifacts.
