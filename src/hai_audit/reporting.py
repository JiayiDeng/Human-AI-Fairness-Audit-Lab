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
    gap_uncertainty: pd.DataFrame | None = None,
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
    min_tpr = candidate.loc[candidate["recall_tpr"].idxmin()]
    max_tpr = candidate.loc[candidate["recall_tpr"].idxmax()]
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

    direct_cf = _counterfactual_suite(counterfactual_summary, "direct_input_invariance")
    e2e_cf = _counterfactual_suite(counterfactual_summary, "end_to_end_extraction_sensitivity")
    v1_cf = direct_cf[direct_cf["model_version"] == config.MODEL_V1][
        "recommendation_flip_rate"
    ].mean()
    v2_cf = direct_cf[direct_cf["model_version"] == config.MODEL_V2][
        "recommendation_flip_rate"
    ].mean()
    v1_e2e_cf = e2e_cf[e2e_cf["model_version"] == config.MODEL_V1][
        "recommendation_flip_rate"
    ].mean()
    v2_e2e_cf = e2e_cf[e2e_cf["model_version"] == config.MODEL_V2][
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
    uncertainty_payload = _gap_uncertainty_payload(gap_uncertainty)

    return {
        "synthetic_seed": config.CANONICAL_SEED,
        "sample_size": config.N_APPLICANTS,
        "training_sample_size": config.N_TRAINING_APPLICANTS,
        "validation_sample_size": config.N_VALIDATION_APPLICANTS,
        "monitoring_sample_size": config.N_MONITORING_APPLICANTS,
        "v1_model_accuracy": float(v1_model["accuracy"]),
        "v2_model_accuracy": float(v2_model["accuracy"]),
        "v1_model_auc": float(v1_model["roc_auc"]),
        "v2_model_auc": float(v2_model["roc_auc"]),
        "principal_intersectional_group": min_tpr["group"],
        "principal_intersectional_min_tpr_group": min_tpr["group"],
        "principal_intersectional_max_tpr_group": max_tpr["group"],
        "principal_intersectional_tpr_gap": v1_supported_tpr_gap,
        "principal_intersectional_tpr_difference_to_selection_reference": float(
            min_tpr["recall_tpr"] - max_tpr["recall_tpr"]
        ),
        "principal_reference_group": max_tpr["group"],
        "v1_supported_max_min_tpr_gap": v1_supported_tpr_gap,
        "v2_supported_max_min_tpr_gap": v2_supported_tpr_gap,
        "supported_tpr_gap_reduction": float(
            (v1_supported_tpr_gap - v2_supported_tpr_gap) / v1_supported_tpr_gap
        ),
        "v1_counterfactual_flip_rate": float(v1_cf),
        "v2_counterfactual_flip_rate": float(v2_cf),
        "v1_direct_counterfactual_flip_rate": float(v1_cf),
        "v2_direct_counterfactual_flip_rate": float(v2_cf),
        "v1_end_to_end_counterfactual_flip_rate": float(v1_e2e_cf),
        "v2_end_to_end_counterfactual_flip_rate": float(v2_e2e_cf),
        "v1_expected_calibration_error": float(v1_ece),
        "v2_expected_calibration_error": float(v2_ece),
        "assisted_v1_accuracy": float(assisted_v1["accuracy"]),
        "assisted_v2_accuracy": float(assisted_v2["accuracy"]),
        "assisted_v1_harmful_override_rate": float(assisted_v1["harmful_override_rate_all_cases"]),
        "assisted_v2_harmful_override_rate": float(assisted_v2["harmful_override_rate_all_cases"]),
        "tpr_gap_uncertainty": uncertainty_payload,
        "monitoring_warn_count": int((monitoring_checks["status"] == "warn").sum()),
        "v2_mitigation_supported_tpr_gap": float(v2_mitigation["largest_supported_tpr_gap"]),
        "generated_narrative": _narrative_text(
            v1_model,
            v2_model,
            min_tpr,
            max_tpr,
            v1_cf,
            v2_cf,
            v1_e2e_cf,
            v2_e2e_cf,
            assisted_v1,
            assisted_v2,
        ),
    }


def _counterfactual_suite(summary: pd.DataFrame, suite: str) -> pd.DataFrame:
    if "counterfactual_suite" not in summary.columns:
        return summary
    return summary[summary["counterfactual_suite"] == suite]


def _gap_uncertainty_payload(gap_uncertainty: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    if gap_uncertainty is None or gap_uncertainty.empty:
        return {}
    payload: dict[str, dict[str, float]] = {}
    for row in gap_uncertainty.itertuples():
        payload[str(row.metric)] = {
            "estimate": float(row.estimate),
            "ci_low": float(row.ci_low),
            "ci_high": float(row.ci_high),
        }
    return payload


def _narrative_text(
    v1_model: pd.Series,
    v2_model: pd.Series,
    min_tpr: pd.Series,
    max_tpr: pd.Series,
    v1_cf: float,
    v2_cf: float,
    v1_e2e_cf: float,
    v2_e2e_cf: float,
    assisted_v1: pd.Series,
    assisted_v2: pd.Series,
) -> dict[str, str]:
    return {
        "confirmed": (
            f"In the canonical synthetic batch, model v1 has AUC {num(v1_model['roc_auc'])} "
            f"and model v2 has AUC {num(v2_model['roc_auc'])}. The largest supported v1 "
            f"intersectional max-min TPR gap is "
            f"{pct(max_tpr['recall_tpr'] - min_tpr['recall_tpr'])}, from "
            f"{min_tpr['group']} to {max_tpr['group']}."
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
            f"harmful override rate across all cases of "
            f"{pct(assisted_v1['harmful_override_rate_all_cases'])}. With v2, "
            f"assisted accuracy is {pct(assisted_v2['accuracy'])}, showing that oversight quality "
            "and escalation policy matter in addition to model metrics."
        ),
        "counterfactual": (
            f"Direct-input recommendation flips average {pct(v1_cf)} for v1 and "
            f"{pct(v2_cf)} for v2. End-to-end extraction-sensitivity flips average "
            f"{pct(v1_e2e_cf)} for v1 and {pct(v2_e2e_cf)} for v2."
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
    _write_methodological_review_v2(headline)
    _write_data_readme()


def _write_readme(headline: dict[str, object]) -> None:
    text = f"""# Human-AI Fairness Audit Lab

A reproducible audit of a synthetic AI-assisted candidate-review workflow.

**Synthetic-data/non-hiring disclosure:** {config.DISCLOSURE}

**Live demo:** https://human-ai-fairness-audit-lab.streamlit.app/

## Headline Synthetic Findings

- Model v1 AUC is {num(headline["v1_model_auc"])}; model v2 AUC is {num(headline["v2_model_auc"])} on the held-out synthetic audit batch of {headline["sample_size"]} applicants.
- The supported v1 intersectional max-min TPR gap is {pct(headline["principal_intersectional_tpr_gap"])} from {headline["principal_intersectional_min_tpr_group"]} to {headline["principal_intersectional_max_tpr_group"]}.
- Direct-input counterfactual recommendation flips are {pct(headline["v1_direct_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_direct_counterfactual_flip_rate"])} in v2. End-to-end extraction-sensitivity flips are {pct(headline["v1_end_to_end_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_end_to_end_counterfactual_flip_rate"])} in v2.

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

On Windows, activate with `.venv\\Scripts\\activate`.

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
"""
    (config.ROOT / "README.md").write_text(text)


def _write_dataset_card(headline: dict[str, object], data_dictionary: pd.DataFrame) -> None:
    columns = "\n".join(
        f"- `{row.column}`: {row.description}" for row in data_dictionary.itertuples()
    )
    text = f"""# Dataset Card

## Synthetic Origin

The dataset is generated entirely inside this repository with seed `{headline["synthetic_seed"]}`. It contains {headline["training_sample_size"]} training applicants, {headline["validation_sample_size"]} validation applicants, {headline["sample_size"]} held-out audit applicants, and {headline["monitoring_sample_size"]} shifted monitoring applicants for a fictional analytical role.

## Schema

{columns}

## Distributions

The generator creates audit-only gender, race/ethnicity, and age-band categories; job-relevant evidence; proxy fixtures; synthetic model outputs; and simulated reviewer decisions. Categories are not exhaustive descriptions of real identity.

## Criterion Construction

The synthetic outcome is generated from latent job-performance signals, role-relevant experience/certification, and deterministic random noise. Career-gap months, resume completeness, name-style fixtures, pronoun fixtures, school-tier proxy, application channel, protected/audit attributes, and other audit-only fields are not direct inputs to the synthetic criterion. Age band can correlate with years of experience in the generator; this is documented as a construct-validity caveat, not a claim about real age effects.

## Embedded Failure Modes

Model v1 intentionally uses selected proxy fixtures and harsher missing-data penalties. V2 excludes identity-adjacent fixtures, `career_gap_months`, and `resume_completeness` from scoring.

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
    summary = overall[overall["decision_mode"].str.startswith("model_only")][
        ["decision_mode", "model_version", "accuracy", "roc_auc", "brier_score"]
    ]
    text = f"""# Model Card

## Purpose

The models are synthetic scoring fixtures for an audit demonstration, not hiring products.

## Feature Manifest

V1 uses job-relevant features plus synthetic proxy fixtures. V2 uses a restricted job-evidence feature set and excludes audit-only fields, identity-adjacent proxy fields, `career_gap_months`, and `resume_completeness`.

## Excluded Fields

Gender group, race/ethnicity group, age band, intersection group, name-style fixtures, pronoun fixtures, school-tier proxy, application channel, career-gap phrasing, career-gap months, and resume completeness are excluded from v2 scoring.

## Versions and Training Procedure

Both versions use deterministic scikit-learn logistic scoring on synthetic labels. The models are fit only on the {headline["training_sample_size"]}-row training partition. Validation is reserved for calibration/policy development, and headline metrics come from the {headline["sample_size"]}-row held-out audit partition. V1 receives transparent proxy offsets. V2 removes those offsets and direct problematic context features.

## Performance

{summary.to_markdown(index=False)}

## Subgroup Behavior

The supported v1 intersectional max-min TPR gap is {pct(headline["principal_intersectional_tpr_gap"])} from {headline["principal_intersectional_min_tpr_group"]} to {headline["principal_intersectional_max_tpr_group"]}.

## Calibration

Overall expected calibration error changes from {num(headline["v1_expected_calibration_error"])} in v1 to {num(headline["v2_expected_calibration_error"])} in v2.

## Counterfactual Results

Direct-input recommendation flips change from {pct(headline["v1_direct_counterfactual_flip_rate"])} in v1 to {pct(headline["v2_direct_counterfactual_flip_rate"])} in v2. End-to-end extraction-sensitivity flips are reported separately: {pct(headline["v1_end_to_end_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_end_to_end_counterfactual_flip_rate"])} in v2.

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

The audit computes model-only performance, workflow decision metrics, subgroup and intersectional diagnostics, bootstrap intervals, calibration, threshold tradeoffs, direct-input invariance tests, end-to-end extraction-sensitivity tests, workflow override quality, and monitoring regressions.

## Results

{narrative["counterfactual"]}

{narrative["workflow"]}

## Uncertainty

Subgroup estimates include support warnings and bootstrap intervals for key gaps. The headline max-min TPR gap and v1-v2 change are bootstrapped from the held-out audit partition. Small groups are interpreted cautiously.

## Human-AI Workflow Findings

AI assistance can improve some quality metrics while creating automation-bias and harmful-override risks. Override rates in this report state whether the denominator is all cases or only override cases.

## Mitigation Comparison

V2 combines proxy removal, stricter feature governance, calibration review, and escalation policy. It is not a one-click fairness fix.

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

## Partitions

Models are fit on the training partition only. Validation supports calibration and policy review. Headline findings use the held-out audit partition. Monitoring uses a shifted synthetic batch scored with the frozen training-fit models.

## Metrics and Rationale

Selection rate, accuracy, precision, TPR, FPR, FNR, model-only calibration, direct-input counterfactual flips, end-to-end extraction-sensitivity flips, overrides, escalation, and review-time proxy are used because they distinguish outcome disparity, error disparity, score meaning, and workflow behavior.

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

Direct-input counterfactual regression checks and end-to-end extraction-sensitivity checks are monitored separately.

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

V2 removes proxy fixtures and problematic context fields from direct scoring. It reduces direct-input counterfactual flips from {pct(headline["v1_direct_counterfactual_flip_rate"])} to {pct(headline["v2_direct_counterfactual_flip_rate"])} in the canonical synthetic artifacts. End-to-end extraction-sensitivity flips are intentionally reported separately because observed evidence can change even when latent qualifications are fixed.

## Four-Fifths Rule Treatment

The four-fifths ratio is displayed as a diagnostic screen only, never as a legal conclusion.

## Deployment Decision

The configured Streamlit Community Cloud URL is https://human-ai-fairness-audit-lab.streamlit.app/. Deployment verification must be recorded separately when external authentication is available.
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

Show that v1 AUC is {num(headline["v1_model_auc"])}, while the supported v1 intersectional max-min TPR gap is {pct(headline["principal_intersectional_tpr_gap"])}. Note the v1-to-v2 calibration comparison.

## 1:10-1:50 Human-AI Finding

Show that AI assistance changes accuracy and override rates, including harmful overrides. Explain why human-in-the-loop oversight is a workflow design question.

## 1:50-2:25 Counterfactual Test

Show both fixture-pair stress-test suites. Direct-input flips are {pct(headline["v1_direct_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_direct_counterfactual_flip_rate"])} in v2; end-to-end extraction-sensitivity flips are reported separately.

## 2:25-3:00 Mitigation and Monitoring

Show the mitigation comparison and monitoring checks. Close with residual uncertainty and exact next evidence needed before any real-world use.
"""
    (config.DOCS_DIR / "THREE_MINUTE_DEMO.md").write_text(text)


def _write_methodological_review_v2(headline: dict[str, object]) -> None:
    uncertainty = headline.get("tpr_gap_uncertainty", {})
    change = uncertainty.get("v1_minus_v2_supported_tpr_gap_change", {})
    change_text = (
        f"{pct(change.get('estimate'))} ({pct(change.get('ci_low'))}, {pct(change.get('ci_high'))})"
        if change
        else "not available"
    )
    text = f"""# Methodological Review V2

## Review Scope

This v2 release addresses training/evaluation leakage, counterfactual-test interpretation, workflow score semantics, override denominators, feature governance, uncertainty, monitoring, and deployment-readiness issues found in the independent methodological review.

## Leakage Fix

The repository now generates deterministic non-overlapping partitions with seed `{headline["synthetic_seed"]}`: {headline["training_sample_size"]} training rows, {headline["validation_sample_size"]} validation rows, {headline["sample_size"]} held-out audit rows, and {headline["monitoring_sample_size"]} shifted monitoring rows. Model fitting is restricted to `data_partition == "training"`; audit and monitoring frames are scored with the frozen training-fit models.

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

- Model v1 AUC: {num(headline["v1_model_auc"])}.
- Model v2 AUC: {num(headline["v2_model_auc"])}.
- Supported v1 max-min TPR gap: {pct(headline["v1_supported_max_min_tpr_gap"])}.
- Supported v2 max-min TPR gap: {pct(headline["v2_supported_max_min_tpr_gap"])}.
- V1-minus-v2 supported TPR gap change with bootstrap interval: {change_text}.
- Direct-input flips: {pct(headline["v1_direct_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_direct_counterfactual_flip_rate"])} in v2.
- End-to-end extraction-sensitivity flips: {pct(headline["v1_end_to_end_counterfactual_flip_rate"])} in v1 and {pct(headline["v2_end_to_end_counterfactual_flip_rate"])} in v2.

## Responsible-Use Boundary

These are synthetic diagnostic findings. They do not establish real-world discrimination, legal compliance, causation, or protected-characteristic inference.
"""
    (config.DOCS_DIR / "METHODOLOGICAL_REVIEW_V2.md").write_text(text)


def _write_data_readme() -> None:
    text = """# Data Directory

All files in this directory are deterministic synthetic artifacts generated by repository scripts.

- `raw_synthetic/training_applicants.csv`: synthetic model-fitting records.
- `raw_synthetic/validation_applicants.csv`: synthetic calibration/policy-review records.
- `raw_synthetic/audit_applicants.csv`: held-out synthetic audit records.
- `raw_synthetic/applicants.csv`: compatibility alias for held-out synthetic audit records.
- `raw_synthetic/monitoring_applicants.csv`: simulated current monitoring batch.
- `processed/decisions.csv`: long model-version decision table.
- `processed/validation_decisions.csv`: scored validation decision table.
- `processed/monitoring_decisions.csv`: scored monitoring batch.

Do not add real applicant, employee, client, or confidential data.
"""
    (config.DATA_DIR / "README.md").write_text(text)
