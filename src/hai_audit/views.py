"""Streamlit page renderers backed by precomputed artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hai_audit import config
from hai_audit import ui


def _artifact_exists() -> bool:
    return (config.METRICS_DIR / "headline_metrics.json").exists()


def _missing_artifacts() -> None:
    st.error("Generated artifacts are missing.")
    st.code(
        "python scripts/generate_demo_data.py\npython scripts/build_artifacts.py", language="bash"
    )


def _mode_key(decision_mode: str, model_version: str) -> str:
    if decision_mode == "human_only":
        return "human_only"
    if decision_mode == "model_only":
        return f"model_only_{model_version}"
    return f"assisted_{model_version}"


def render_executive_summary() -> None:
    ui.configure_page("Human-AI Fairness Audit Lab")
    if not _artifact_exists():
        _missing_artifacts()
        return
    headline = ui.artifact_json("artifacts/metrics/headline_metrics.json")
    overall = ui.artifact_csv("artifacts/metrics/overall_metrics.csv")
    monitoring = ui.artifact_csv("artifacts/reports/monitoring_checks.csv")
    mitigation = ui.artifact_csv("artifacts/metrics/mitigation_comparison.csv")
    workflow = ui.artifact_csv("artifacts/metrics/workflow_summary.csv")

    st.title("Human-AI Fairness Audit Lab")
    st.caption("A reproducible audit of a synthetic AI-assisted candidate-review workflow")

    cols = st.columns(5)
    cols[0].metric("Synthetic applicants", f"{headline['sample_size']:,}")
    cols[1].metric("V1 model AUC", ui.dec(headline["v1_model_auc"]))
    cols[2].metric("V2 model AUC", ui.dec(headline["v2_model_auc"]))
    cols[3].metric(
        "Supported v1 max-min TPR gap",
        ui.pct(headline["principal_intersectional_tpr_gap"]),
    )
    cols[4].metric(
        "V2 direct CF flip rate",
        ui.pct(headline["v2_direct_counterfactual_flip_rate"]),
    )

    left, right = st.columns([1.15, 0.85])
    with left:
        st.subheader("Decision-Ready Synthetic Findings")
        narrative = headline["generated_narrative"]
        st.markdown(
            f"""
            **Confirmed in this synthetic evaluation.** {narrative["confirmed"]}

            **Plausible explanation.** {narrative["plausible_explanation"]}

            **Not established.** {narrative["not_established"]}

            **Recommended next evidence.** {narrative["recommended_next_evidence"]}
            """
        )
        st.subheader("Monitoring Status")
        status = monitoring.copy()
        status["status_label"] = status["status"].map(ui.status_label)
        st.dataframe(
            status[["check", "status_label", "baseline", "current", "change", "threshold"]],
            width="stretch",
            hide_index=True,
        )
    with right:
        st.subheader("V1 vs V2")
        model_rows = overall[overall["decision_mode"].str.startswith("model_only")]
        fig = ui.bar_chart(
            model_rows,
            x="model_version",
            y="accuracy",
            color="model_version",
            title="Model-only accuracy by synthetic version",
            labels={"model_version": "Model version", "accuracy": "Accuracy"},
        )
        st.plotly_chart(fig, width="stretch")
        st.subheader("Recommendations")
        st.markdown(
            """
            1. Retire v1-style proxy-sensitive scoring in this synthetic workflow.
            2. Keep escalation bands around uncertain or disputed recommendations.
            3. Monitor subgroup support, calibration, counterfactual flips, and override quality together.
            """
        )

    st.subheader("Mitigation Comparison")
    st.dataframe(mitigation, width="stretch", hide_index=True)
    ui.method_note(
        "Metrics are computed from deterministic synthetic artifacts; disparities are diagnostic signals, not legal conclusions."
    )
    ui.download_dataframe(workflow, "Download workflow summary", "workflow_summary.csv")


def render_data_context() -> None:
    ui.configure_page("Data and Decision Context")
    if not _artifact_exists():
        _missing_artifacts()
        return
    applicants = ui.artifact_csv("data/raw_synthetic/applicants.csv")
    dictionary = ui.artifact_csv("artifacts/reports/data_dictionary.csv")
    checks = ui.artifact_csv("artifacts/reports/data_quality_checks.csv")
    manifest = ui.artifact_json("artifacts/reports/model_feature_manifest.json")

    st.title("Data and Decision Context")
    st.markdown(
        "The dataset is synthetic and separates job-relevant evidence, audit-only attributes, and proxy fixtures."
    )
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR;
          LatentJobSignals -> SyntheticCriterion;
          LatentJobSignals -> ObservedEvidence;
          DocumentFixtures -> ObservedEvidence;
          ObservedEvidence -> ModelScoring;
          ObservedEvidence -> HumanReview;
          ModelScoring -> AssistedReview;
          HumanReview -> AssistedReview;
          AssistedReview -> AuditMetrics;
          ModelScoring -> AuditMetrics;
          AuditAttributes -> AuditMetrics;
        }
        """
    )

    partition_label = str(applicants["data_partition"].iloc[0])
    cols = st.columns(4)
    cols[0].metric("Applicants", f"{len(applicants):,}")
    cols[1].metric("Qualified synthetic outcome", ui.pct(applicants["qualified_outcome"].mean()))
    cols[2].metric(
        "Incomplete records", ui.pct((applicants["missingness_pattern"] != "Complete").mean())
    )
    cols[3].metric("Displayed partition", partition_label)

    feature_cols = st.columns(3)
    feature_cols[0].subheader("Job-Relevant Features")
    feature_cols[0].write(pd.DataFrame({"feature": manifest["job_relevant_features"]}))
    feature_cols[1].subheader("Audit-Only Fields")
    feature_cols[1].write(pd.DataFrame({"field": manifest["audit_only_features"]}))
    feature_cols[2].subheader("V2 Scoring Features")
    feature_cols[2].write(pd.DataFrame({"feature": manifest["model_v2_features"]}))

    st.subheader("Group Counts")
    group_counts = (
        applicants.groupby(["gender_group", "race_ethnicity_group"]).size().reset_index(name="n")
    )
    fig = px.bar(
        group_counts,
        x="race_ethnicity_group",
        y="n",
        color="gender_group",
        barmode="group",
        color_discrete_sequence=ui.PALETTE,
        title="Synthetic applicant counts by audit group",
        labels={
            "race_ethnicity_group": "Race/ethnicity group",
            "n": "Applicants",
            "gender_group": "Gender group",
        },
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Missingness and SQL Checks")
    missing = applicants["missingness_pattern"].value_counts(normalize=True).reset_index()
    missing.columns = ["missingness_pattern", "share"]
    st.plotly_chart(
        ui.bar_chart(
            missing,
            "missingness_pattern",
            "share",
            "missingness_pattern",
            "Synthetic missingness pattern share",
            {"missingness_pattern": "Missingness pattern", "share": "Share"},
        ),
        width="stretch",
    )
    st.dataframe(checks, width="stretch", hide_index=True)
    ui.method_note(
        "DuckDB checks validate uniqueness, score ranges, row counts, required fields, and protected-field exclusion from model manifests."
    )
    ui.download_dataframe(dictionary, "Download data dictionary", "data_dictionary.csv")


def render_subgroup_audit() -> None:
    ui.configure_page("Subgroup Audit")
    if not _artifact_exists():
        _missing_artifacts()
        return
    controls = ui.sidebar_controls()
    group_metrics = ui.artifact_csv("artifacts/metrics/group_metrics.csv")
    mode = _mode_key(str(controls["decision_mode"]), str(controls["model_version"]))
    attribute = str(controls["protected_attribute"])
    frame = group_metrics[
        (group_metrics["decision_mode"] == mode) & (group_metrics["attribute"] == attribute)
    ].copy()

    st.title("Subgroup Audit")
    st.caption(f"Decision mode: {mode}; grouping: {attribute}")
    cols = st.columns(3)
    if not frame.empty:
        supported = frame[frame["support_warning"] == "supported"]
        candidate = supported if not supported.empty else frame
        tpr_gap = candidate["recall_tpr"].max() - candidate["recall_tpr"].min()
        fpr_gap = candidate["false_positive_rate"].max() - candidate["false_positive_rate"].min()
        min_ratio = frame.loc[frame["selection_rate_ratio"].idxmin()]
        cols[0].metric("Supported max-min TPR gap", ui.pct(tpr_gap))
        cols[1].metric("Supported max-min FPR gap", ui.pct(fpr_gap))
        cols[2].metric("Lowest selection ratio", ui.dec(min_ratio["selection_rate_ratio"]))

    st.plotly_chart(
        ui.bar_chart(
            frame,
            "group",
            "selection_rate",
            "support_warning",
            "Selection rate by group",
            {"group": "Group", "selection_rate": "Selection rate", "support_warning": "Support"},
        ),
        width="stretch",
    )
    error_long = frame.melt(
        id_vars=["group"],
        value_vars=["recall_tpr", "false_positive_rate", "false_negative_rate"],
        var_name="metric",
        value_name="value",
    )
    st.plotly_chart(
        ui.bar_chart(
            error_long,
            "group",
            "value",
            "metric",
            "Error and opportunity metrics by group",
            {"group": "Group", "value": "Rate", "metric": "Metric"},
        ),
        width="stretch",
    )
    st.dataframe(frame, width="stretch", hide_index=True)
    ui.method_note(
        "Reference groups are selected by highest selection rate in the current context. Intervals are deterministic bootstrap estimates."
    )


def render_calibration_thresholds() -> None:
    ui.configure_page("Calibration and Thresholds")
    if not _artifact_exists():
        _missing_artifacts()
        return
    controls = ui.sidebar_controls()
    version = str(controls["model_version"])
    threshold = float(controls["threshold"])
    bins = ui.artifact_csv("artifacts/metrics/calibration_bins.csv")
    summary = ui.artifact_csv("artifacts/metrics/calibration_summary.csv")
    thresholds = ui.artifact_csv("artifacts/metrics/threshold_curve.csv")

    st.title("Calibration and Thresholds")
    grouping_options = sorted(bins["grouping"].unique())
    grouping = st.sidebar.selectbox("Calibration grouping", grouping_options)
    version_bins = bins[(bins["model_version"] == version) & (bins["grouping"] == grouping)]
    group_options = sorted(version_bins["group"].unique())
    group = st.sidebar.selectbox("Calibration group", group_options)
    version_bins = version_bins[version_bins["group"] == group]
    unstable_bins = int((version_bins["support_warning"] != "supported").sum())
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=version_bins["mean_score"],
            y=version_bins["observed_rate"],
            mode="lines+markers",
            name="Observed",
        )
    )
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal"))
    fig.update_layout(
        title=f"Reliability diagram for {version}: {grouping} = {group}",
        xaxis_title="Mean model score",
        yaxis_title="Observed synthetic outcome rate",
        margin=dict(l=20, r=20, t=60, b=40),
    )
    st.plotly_chart(fig, width="stretch")
    if unstable_bins:
        st.warning(f"{unstable_bins} displayed calibration bins have fewer than 30 cases.")

    selected = thresholds[
        (thresholds["model_version"] == version) & (thresholds["threshold"] == threshold)
    ]
    if not selected.empty:
        row = selected.iloc[0]
        cols = st.columns(5)
        cols[0].metric("Accuracy", ui.pct(row["accuracy"]))
        cols[1].metric("Precision", ui.pct(row["precision"]))
        cols[2].metric("Recall/TPR", ui.pct(row["recall_tpr"]))
        cols[3].metric("Selection rate", ui.pct(row["selection_rate"]))
        cols[4].metric("Escalation workload", ui.pct(row["escalation_workload"]))

    st.plotly_chart(
        ui.line_chart(
            thresholds[thresholds["model_version"] == version],
            "threshold",
            "accuracy",
            None,
            "Accuracy across thresholds",
            {"threshold": "Threshold", "accuracy": "Accuracy"},
        ),
        width="stretch",
    )
    tradeoff = thresholds[thresholds["model_version"] == version].melt(
        id_vars=["threshold"],
        value_vars=[
            "largest_tpr_gap",
            "largest_fpr_gap",
            "selection_rate_ratio",
            "escalation_workload",
        ],
        var_name="metric",
        value_name="value",
    )
    st.plotly_chart(
        ui.line_chart(
            tradeoff,
            "threshold",
            "value",
            "metric",
            "Fairness and workload tradeoffs across thresholds",
            {"threshold": "Threshold", "value": "Value", "metric": "Metric"},
        ),
        width="stretch",
    )
    st.subheader("Calibration Summary")
    st.dataframe(summary, width="stretch", hide_index=True)
    ui.method_note(
        "Threshold choices encode tradeoffs among accuracy, error rates, selection, and workload; there is no universal fairness threshold."
    )


def render_counterfactual_tests() -> None:
    ui.configure_page("Counterfactual Tests")
    if not _artifact_exists():
        _missing_artifacts()
        return
    summary = ui.artifact_csv("artifacts/metrics/counterfactual_summary.csv")
    scored = ui.artifact_csv("artifacts/metrics/counterfactual_scored.csv")
    integrity = ui.artifact_csv("artifacts/reports/counterfactual_integrity.csv")
    suites = sorted(summary["counterfactual_suite_label"].unique())
    suite_label = st.sidebar.selectbox("Counterfactual suite", suites)
    suite_key = summary[summary["counterfactual_suite_label"] == suite_label][
        "counterfactual_suite"
    ].iloc[0]
    summary = summary[summary["counterfactual_suite"] == suite_key]
    scored = scored[scored["counterfactual_suite"] == suite_key]
    integrity = integrity[integrity["counterfactual_suite"] == suite_key]
    dimensions = sorted(summary["counterfactual_dimension"].unique())
    dimension = st.sidebar.selectbox("Fixture dimension", dimensions)

    st.title(suite_label)
    frame = summary[summary["counterfactual_dimension"] == dimension]
    cols = st.columns(4)
    v1 = frame[frame["model_version"] == config.MODEL_V1].iloc[0]
    v2 = frame[frame["model_version"] == config.MODEL_V2].iloc[0]
    cols[0].metric("V1 flip rate", ui.pct(v1["recommendation_flip_rate"]))
    cols[1].metric("V2 flip rate", ui.pct(v2["recommendation_flip_rate"]))
    cols[2].metric("V1 mean abs score change", ui.dec(v1["mean_absolute_score_change"]))
    cols[3].metric(
        "Integrity status", "Pass" if (integrity["status"] == "pass").all() else "Review"
    )

    st.plotly_chart(
        ui.bar_chart(
            frame,
            "model_version",
            "recommendation_flip_rate",
            "model_version",
            f"Recommendation flip rate for {dimension}",
            {"model_version": "Model version", "recommendation_flip_rate": "Flip rate"},
        ),
        width="stretch",
    )
    examples = scored[scored["counterfactual_dimension"] == dimension].head(24)
    st.subheader("Inspectable Synthetic Pairs")
    st.dataframe(
        examples[
            [
                "counterfactual_id",
                "counterfactual_variant",
                "counterfactual_suite_label",
                "model_version",
                "changed_field",
                "baseline_value",
                "test_value",
                "observed_changed_fields",
                "model_score",
                "model_recommendation",
                "model_rationale_summary",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    st.subheader("All Dimensions")
    st.dataframe(summary, width="stretch", hide_index=True)
    ui.method_note(
        "Fixtures are controlled stress tests. They are not estimates of real-world causal effects, and names are not used to infer real identity."
    )


def render_human_ai_workflow() -> None:
    ui.configure_page("Human-AI Workflow")
    if not _artifact_exists():
        _missing_artifacts()
        return
    workflow = ui.artifact_csv("artifacts/metrics/workflow_summary.csv")
    overrides_conf = ui.artifact_csv("artifacts/metrics/override_by_confidence.csv")
    overrides_group = ui.artifact_csv("artifacts/metrics/override_by_group.csv")
    disagreements = ui.artifact_csv("artifacts/metrics/disagreement_matrix.csv")

    st.title("Human-AI Workflow")
    st.dataframe(workflow, width="stretch", hide_index=True)
    assisted = workflow[workflow["decision_mode"] == "ai_assisted"]
    st.plotly_chart(
        ui.bar_chart(
            assisted,
            "model_version",
            "harmful_override_rate_all_cases",
            "model_version",
            "Harmful override rate across all cases by assisted model version",
            {
                "model_version": "Model version",
                "harmful_override_rate_all_cases": "Harmful override rate across all cases",
            },
        ),
        width="stretch",
    )
    st.plotly_chart(
        ui.bar_chart(
            overrides_conf,
            "confidence_bin",
            "incorrect_high_confidence_acceptance_rate",
            "model_version",
            "Automation-bias diagnostic by confidence bin",
            {
                "confidence_bin": "Confidence bin",
                "incorrect_high_confidence_acceptance_rate": "Incorrect high-confidence acceptance",
            },
        ),
        width="stretch",
    )
    top_groups = overrides_group.sort_values(
        "harmful_override_rate_all_cases", ascending=False
    ).head(20)
    st.subheader("Subgroup Override Quality")
    st.dataframe(top_groups, width="stretch", hide_index=True)
    st.subheader("Disagreement Matrix")
    st.dataframe(disagreements, width="stretch", hide_index=True)
    ui.method_note(
        "The assisted workflow can improve some synthetic quality metrics while still creating automation-bias and subgroup override risks."
    )


def render_monitoring_mitigations() -> None:
    ui.configure_page("Monitoring and Mitigations")
    if not _artifact_exists():
        _missing_artifacts()
        return
    checks = ui.artifact_csv("artifacts/reports/monitoring_checks.csv")
    mitigation = ui.artifact_csv("artifacts/metrics/mitigation_comparison.csv")
    scorecard = ui.artifact_json("artifacts/reports/scorecard.json")

    st.title("Monitoring and Mitigations")
    checks_display = checks.copy()
    checks_display["status_label"] = checks_display["status"].map(ui.status_label)
    st.dataframe(checks_display, width="stretch", hide_index=True)
    st.plotly_chart(
        ui.bar_chart(
            checks_display,
            "check",
            "change",
            "status_label",
            "Baseline versus current monitoring-batch changes",
            {"check": "Regression check", "change": "Observed change", "status_label": "Status"},
        ),
        width="stretch",
    )
    st.subheader("Mitigation Comparison")
    st.dataframe(mitigation, width="stretch", hide_index=True)
    st.markdown(
        "Monitoring thresholds are configurable governance choices in this demo. They are not universal standards or legal tests."
    )
    st.subheader("Downloadable Artifacts")
    st.json(scorecard["artifact_files"])
    for label, relative in [
        ("Audit report", "docs/AUDIT_REPORT.md"),
        ("Monitoring plan", "docs/MONITORING_PLAN.md"),
        ("Decision log", "docs/DECISION_LOG.md"),
    ]:
        path = config.ROOT / relative
        st.download_button(label, path.read_text(), file_name=Path(relative).name)
    ui.method_note(
        "Current-batch monitoring is simulated from deterministic synthetic data with a documented shift in channel and missingness."
    )
