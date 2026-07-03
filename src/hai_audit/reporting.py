"""Artifact assembly, narrative summaries, and generated documentation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from hai_audit import config


def pct(value: float, digits: int = 1) -> str:
    """Format a proportion as a percentage string."""
    if pd.isna(value):
        return "not available"
    return f"{100 * value:.{digits}f}%"


def num(value: float, digits: int = 3) -> str:
    """Format a numeric value for narrative text."""
    if pd.isna(value):
        return "not available"
    return f"{value:.{digits}f}"


def build_headline_metrics(
    overall: pd.DataFrame,
    group_metrics: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    counterfactual_summary: pd.DataFrame,
    workflow: pd.DataFrame,
    monitoring_checks: pd.DataFrame,
    mitigation: pd.DataFrame,
) -> dict[str, object]:
    """Build a compact scorecard from computed artifacts."""
    v1_model = overall[overall["decision_mode"] == f"model_only_{config.MODEL_V1}"].iloc[0]
    v2_model = overall[overall["decision_mode"] == f"model_only_{config.MODEL_V2}"].iloc[0]
    assisted_v1 = workflow[
        (workflow["decision_mode"] == "ai_assisted")
        & (workflow["model_version"] == config.MODEL_V1)
    ].iloc[0]
    assisted_v2 = workflow[
        (workflow["decision_mode"] == "ai_assisted")
        & (workflow["model_version"] == config.MODEL_V2)
    ].iloc[0]
    subgroup = group_metrics[
        (group_metrics["decision_mode"] == f"model_only_{config.MODEL_V1}")
        & (group_metrics["attribute"] == config.INTERSECTION_ATTRIBUTE)
    ].copy()
    supported = subgroup[subgroup["support_warning"] == "supported"]
    candidate = supported if not supported.empty else subgroup
    principal = candidate.loc[candidate["recall_tpr_difference"].abs().idxmax()]
    v1_supported_tpr_gap = float(candidate["recall_tpr"].max() - candidate["recall_tpr"].min())
    v2_subgroup = group_metrics[
        (group_metrics["decision_mode"] == f"model_only_{config.MODEL_V2}")
        & (group_metrics["attribute"] == config.INTERSECTION_ATTRIBUTE)
    ].copy()
    v2_supported = v2_subgroup[v2_subgroup["support_warning"] == "supported"]
    v2_candidate = v2_supported if not v2_supported.empty else v2_subgroup
    v2_supported_tpr_gap = float(
        v2_candidate["recall_tpr"].max() - v2_candidate["recall_tpr"].min()
    )

    v1_cf = counterfactual_summary[counterfactual_summary["model_version"] == config.MODEL_V1][
        "recommendation_flip_rate"
    ].mean()
    v2_cf = counterfactual_summary[counterfactual_summary["model_version"] == config.MODEL_V2][
        "recommendation_flip_rate"
    ].mean()
    v1_ece = calibration_summary[
        (calibration_summary["model_version"] == config.MODEL_V1)
        & (calibration_summary["group"] == "Overall")
    ]["expected_calibration_error"].iloc[0]
    v2_ece = calibration_summary[
        (calibration_summary["model_version"] == config.MODEL_V2)
        & (calibration_summary["group"] == "Overall")
    ]["expected_calibration_error"].iloc[0]
    v2_mitigation = mitigation[mitigation["mitigation_variant"] == "v2_combined_mitigation"].iloc[0]

    return {
        "synthetic_seed": config.CANONICAL_SEED,
        "sample_size": config.N_APPLICANTS,
        "v1_model_accuracy": float(v1_model["accuracy"]),
        "v2_model_accuracy": float(v2_model["accuracy"]),
        "v1_model_auc": float(v1_model["roc_auc"]),
        "v2_model_auc": float(v2_model["roc_auc"]),
        "principal_intersectional_group": principal["group"],
        "principal_intersectional_tpr_gap": float(principal["recall_tpr_difference"]),
        "principal_intersectional_tpr_difference_to_selection_reference": float(
            principal["recall_tpr_difference"]
        ),
        "principal_reference_group": principal["reference_group"],
        "v1_supported_max_min_tpr_gap": v1_supported_tpr_gap,
        "v2_supported_max_min_tpr_gap": v2_supported_tpr_gap,
        "supported_tpr_gap_reduction": float(
            (v1_supported_tpr_gap - v2_supported_tpr_gap) / v1_supported_tpr_gap
        ),
        "v1_counterfactual_flip_rate": float(v1_cf),
        "v2_counterfactual_flip_rate": float(v2_cf),
        "v1_expected_calibration_error": float(v1_ece),
        "v2_expected_calibration_error": float(v2_ece),
        "assisted_v1_accuracy": float(assisted_v1["accuracy"]),
        "assisted_v2_accuracy": float(assisted_v2["accuracy"]),
        "assisted_v1_harmful_override_rate": float(assisted_v1["harmful_override_rate"]),
        "assisted_v2_harmful_override_rate": float(assisted_v2["harmful_override_rate"]),
        "monitoring_warn_count": int((monitoring_checks["status"] == "warn").sum()),
        "v2_mitigation_supported_tpr_gap": float(v2_mitigation["largest_supported_tpr_gap"]),
        "generated_narrative": _narrative_text(
            v1_model,
            v2_model,
            principal,
            v1_cf,
            v2_cf,
            assisted_v1,
            assisted_v2,
        ),
    }


def _narrative_text(
    v1_model: pd.Series,
    v2_model: pd.Series,
    principal: pd.Series,
    v1_cf: float,
    v2_cf: float,
    assisted_v1: pd.Series,
    assisted_v2: pd.Series,
) -> dict[str, str]:
    return {
        "confirmed": (
            f"In the canonical synthetic batch, model v1 has AUC {num(v1_model['roc_auc'])} "
            f"and model v2 has AUC {num(v2_model['roc_auc'])}. The largest supported v1 "
            f"intersectional TPR difference is {pct(principal['recall_tpr_difference'])} "
            f"for {principal['group']} relative to {principal['reference_group']}."
        ),
        "plausible_explanation": (
            "The generator intentionally makes v1 sensitive to school-tier, template, name-style, "
            "pronoun, channel, and missingness fixtures. V2 removes those identity-adjacent "
            "fixtures and applies milder missing-data handling, which is consistent with the "
            "lower counterfactual flip rate."
        ),
        "not_established": (
            "These synthetic results do not establish real-world discrimination, legal compliance, "
            "causation, or protected-characteristic inference."
        ),
        "recommended_next_evidence": (
            "A real deployment would need criterion validation, qualitative review of workflow "
            "causes, accessibility review, monitoring on production-like data, and governance "
            "approval before use in any high-impact setting."
        ),
        "workflow": (
            f"AI assistance with v1 changes accuracy to {pct(assisted_v1['accuracy'])} and has a "
            f"harmful override rate of {pct(assisted_v1['harmful_override_rate'])}. With v2, "
            f"assisted accuracy is {pct(assisted_v2['accuracy'])}, showing that oversight quality "
            "and escalation policy matter in addition to model metrics."
        ),
        "counterfactual": (
            f"V1 counterfactual recommendation flips average {pct(v1_cf)} across fixture "
            f"dimensions, compared with {pct(v2_cf)} for v2."
        ),
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def write_documentation(
    headline: dict[str, object],
    overall: pd.DataFrame,
    data_dictionary: pd.DataFrame,
    monitoring_report: dict[str, object],
) -> None:
    """Write README and documentation artifacts from computed results."""
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    _write_readme(headline)
    _write_dataset_card(headline, data_dictionary)
    _write_model_card(headline, overall)
    _write_audit_report(headline)
    _write_fairness_test_plan()
    _write_monitoring_plan(monitoring_report)
    _write_decision_log(headline)
    _write_limitations()
    _write_three_minute_demo(headline)
    _write_data_readme()


def _write_readme(headline: dict[str, object]) -> None:
    text = f"""# Human-AI Fairness Audit Lab

A reproducible audit of a synthetic AI-assisted candidate-review workflow.

**Synthetic-data/non-hiring disclosure:** {config.DISCLOSURE}

**Live demo:** not deployed from this local build. The repository is prepared for Streamlit Community Cloud with `app.py` as the entry point and no required secrets.

## Headline Synthetic Findings

- Model v1 AUC is {num(headline["v1_model_auc"])}; model v2 AUC is {num(headline["v2_model_auc"])} on the canonical synthetic batch of {headline["sample_size"]} applicants.
- The largest supported v1 intersectional TPR difference is {pct(headline["principal_intersectional_tpr_gap"])} for {headline["principal_intersectional_group"]} relative to {headline["principal_reference_group"]}.
- Counterfactual recommendation flips decrease from {pct(headline["v1_counterfactual_flip_rate"])} in v1 to {pct(headline["v2_counterfactual_flip_rate"])} in v2.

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

On Windows, activate with `.venv\\Scripts\\activate`.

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
"""
    (config.ROOT / "README.md").write_text(text)


def _write_dataset_card(headline: dict[str, object], data_dictionary: pd.DataFrame) -> None:
    columns = "\n".join(
        f"- `{row.column}`: {row.description}" for row in data_dictionary.itertuples()
    )
    text = f"""# Dataset Card

## Synthetic Origin

The dataset is generated entirely inside this repository with seed `{headline["synthetic_seed"]}`. It contains {headline["sample_size"]} synthetic applicants for a fictional analytical role.

## Schema

{columns}

## Distributions

The generator creates audit-only gender, race/ethnicity, and age-band categories; job-relevant evidence; proxy fixtures; synthetic model outputs; and simulated reviewer decisions. Categories are not exhaustive descriptions of real identity.

## Embedded Failure Modes

Model v1 intentionally uses selected proxy fixtures and harsher missing-data penalties. V2 excludes identity-adjacent fixtures and reduces missing-data sensitivity.

## Protected/Audit Attributes

Protected attributes are available only for audit analysis and are excluded from model feature manifests.

## Missingness

Missingness is synthetic and varies by resume template and channel to create a measurable data-quality risk.

## Prohibited Use and Privacy

This data must not be used for real hiring, employment, legal, or compliance decisions. It contains no real applicants, contact fields, resumes, or personal data.

## Reproduction

Run `python scripts/generate_demo_data.py` followed by `python scripts/build_artifacts.py`.
"""
    (config.DOCS_DIR / "DATASET_CARD.md").write_text(text)


def _write_model_card(headline: dict[str, object], overall: pd.DataFrame) -> None:
    summary = overall[["decision_mode", "model_version", "accuracy", "roc_auc", "brier_score"]]
    text = f"""# Model Card

## Purpose

The models are synthetic scoring fixtures for an audit demonstration, not hiring products.

## Feature Manifest

V1 uses job-relevant features plus synthetic proxy fixtures. V2 uses job-relevant features and excludes audit-only and identity-adjacent proxy fields.

## Excluded Fields

Gender group, race/ethnicity group, age band, and intersection group are excluded from model features.

## Versions and Training Procedure

Both versions use deterministic scikit-learn logistic scoring on synthetic labels. V1 receives transparent proxy offsets. V2 removes those offsets and uses milder missing-data handling.

## Performance

{summary.to_markdown(index=False)}

## Subgroup Behavior

The largest supported v1 intersectional TPR difference is {pct(headline["principal_intersectional_tpr_gap"])} for {headline["principal_intersectional_group"]} relative to {headline["principal_reference_group"]}.

## Calibration

Overall expected calibration error changes from {num(headline["v1_expected_calibration_error"])} in v1 to {num(headline["v2_expected_calibration_error"])} in v2.

## Counterfactual Results

Recommendation flips change from {pct(headline["v1_counterfactual_flip_rate"])} in v1 to {pct(headline["v2_counterfactual_flip_rate"])} in v2.

## Limitations and Monitoring

The models are synthetic and do not establish real-world validity, causation, legal compliance, or fairness. Monitoring checks are configurable governance controls.
"""
    (config.DOCS_DIR / "MODEL_CARD.md").write_text(text)


def _write_audit_report(headline: dict[str, object]) -> None:
    narrative = headline["generated_narrative"]
    text = f"""# Audit Report

## Executive Summary

{narrative["confirmed"]}

## Methods

The audit computes overall performance, subgroup and intersectional metrics, bootstrap intervals, calibration, threshold tradeoffs, counterfactual fixture tests, workflow override quality, and monitoring regressions.

## Results

{narrative["counterfactual"]}

{narrative["workflow"]}

## Uncertainty

Subgroup estimates include support warnings and bootstrap intervals for key gaps. Small groups are interpreted cautiously.

## Human-AI Workflow Findings

AI assistance can improve some quality metrics while creating automation-bias and harmful-override risks.

## Mitigation Comparison

V2 combines proxy removal, milder missing-data handling, calibration, and escalation policy. It is not a one-click fairness fix.

## Residual Risks

{narrative["not_established"]}

## Recommendations

1. Treat v1 proxy sensitivity as an observed issue in this synthetic evaluation.
2. Prefer v2-style feature exclusion and escalation controls for the demo workflow.
3. Continue monitoring subgroup support, calibration, counterfactual failures, and override quality.

## Recommended Next Evidence

{narrative["recommended_next_evidence"]}
"""
    (config.DOCS_DIR / "AUDIT_REPORT.md").write_text(text)


def _write_fairness_test_plan() -> None:
    text = f"""# Fairness Test Plan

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

## Metrics and Rationale

Selection rate, accuracy, precision, TPR, FPR, FNR, calibration, counterfactual flips, overrides, escalation, and review-time proxy are used because they distinguish outcome disparity, error disparity, score meaning, and workflow behavior.

## Reference Groups

Default reference group is the group with the highest selection rate in the selected context.

## Intersectional Strategy

Primary intersections are `gender_group x race_ethnicity_group`; support warnings apply when `n < {config.MIN_GROUP_N}` or positives `< {config.MIN_POSITIVE_OUTCOMES}`.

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
"""
    (config.DOCS_DIR / "FAIRNESS_TEST_PLAN.md").write_text(text)


def _write_monitoring_plan(monitoring_report: dict[str, object]) -> None:
    thresholds = "\n".join(
        f"- `{key}`: {value}" for key, value in monitoring_report["configured_thresholds"].items()
    )
    text = f"""# Monitoring Plan

## Metrics

Population drift, missingness, outcome prevalence, selection rate, performance, subgroup gaps, calibration, counterfactual flip rate, override patterns, escalation rate, and support sufficiency.

## Cadence

Monthly synthetic batch review in this demo; before/after every material model or workflow change.

## Configurable Thresholds

{thresholds}

## Sample-Size Controls

Warn when subgroup `n < {config.MIN_GROUP_N}` or positive synthetic outcomes `< {config.MIN_POSITIVE_OUTCOMES}`.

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
"""
    (config.DOCS_DIR / "MONITORING_PLAN.md").write_text(text)


def _write_decision_log(headline: dict[str, object]) -> None:
    text = f"""# Decision Log

## Synthetic-Only Boundary

Used deterministic synthetic data only. This protects privacy and keeps the repository public-demo safe.

## No Single Fairness Metric

No single metric is treated as definitive because selection rates, error rates, calibration, counterfactual consistency, workload, and uncertainty answer different audit questions.

## V1 Failure Mode

V1 intentionally includes identity-adjacent fixtures and harsher missing-data penalties to create an auditable failure mode.

## V2 Mitigation

V2 removes proxy fixtures and reduces missing-data sensitivity. It reduces counterfactual flips from {pct(headline["v1_counterfactual_flip_rate"])} to {pct(headline["v2_counterfactual_flip_rate"])} in the canonical synthetic artifacts.

## Four-Fifths Rule Treatment

The four-fifths ratio is displayed as a diagnostic screen only, never as a legal conclusion.

## Deployment Decision

The repository is prepared for Streamlit Community Cloud. No live URL is recorded unless verified after deployment.
"""
    (config.DOCS_DIR / "DECISION_LOG.md").write_text(text)


def _write_limitations() -> None:
    text = """# Limitations

## Methodological Limitations

The synthetic outcome is not a validated criterion. The workflow is simplified and cannot represent all real review dynamics.

## Simulation Limitations

Failure mechanisms are intentionally embedded and transparent. They are useful for testing audit methods but are not estimates of real-world mechanisms.

## Generalizability Limitations

Synthetic categories, distributions, and findings do not generalize to real applicant populations.

## Causal Limitations

Observed disparities do not establish causation or source attribution outside the known synthetic generator.

## Legal Limitations

Nothing in this repository is legal advice or a compliance certification.

## Deployment Limitations

The public app runs from committed artifacts and does not include authentication, private storage, or production monitoring integrations.
"""
    (config.DOCS_DIR / "LIMITATIONS.md").write_text(text)


def _write_three_minute_demo(headline: dict[str, object]) -> None:
    text = f"""# Three-Minute Demo

## 0:00-0:30 Context

Open with the disclosure: this is a synthetic audit lab, not a hiring recommendation system.

## 0:30-1:10 Core Subgroup and Calibration Finding

Show that v1 AUC is {num(headline["v1_model_auc"])}, while the largest supported v1 intersectional TPR difference is {pct(headline["principal_intersectional_tpr_gap"])}. Note the v1-to-v2 calibration comparison.

## 1:10-1:50 Human-AI Finding

Show that AI assistance changes accuracy and override rates, including harmful overrides. Explain why human-in-the-loop oversight is a workflow design question.

## 1:50-2:25 Counterfactual Test

Show fixture-pair stress tests. V1 flips {pct(headline["v1_counterfactual_flip_rate"])}; v2 flips {pct(headline["v2_counterfactual_flip_rate"])}.

## 2:25-3:00 Mitigation and Monitoring

Show the mitigation comparison and monitoring checks. Close with residual uncertainty and exact next evidence needed before any real-world use.
"""
    (config.DOCS_DIR / "THREE_MINUTE_DEMO.md").write_text(text)


def _write_data_readme() -> None:
    text = """# Data Directory

All files in this directory are deterministic synthetic artifacts generated by repository scripts.

- `raw_synthetic/applicants.csv`: baseline synthetic applicant records.
- `raw_synthetic/monitoring_applicants.csv`: simulated current monitoring batch.
- `processed/decisions.csv`: long model-version decision table.
- `processed/monitoring_decisions.csv`: scored monitoring batch.

Do not add real applicant, employee, client, or confidential data.
"""
    (config.DATA_DIR / "README.md").write_text(text)
