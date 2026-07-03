"""Human-AI workflow summaries."""

from __future__ import annotations

import pandas as pd

from hai_audit import config
from hai_audit.metrics import binary_classification_metrics, support_warning


def workflow_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    """Summarize human-only, model-only, and assisted workflow quality/workload."""
    rows = []
    human = decisions[decisions["model_version"] == config.MODEL_V1].copy()
    human_metrics = binary_classification_metrics(
        human["qualified_outcome"], human["human_final_decision"], human["human_review_score"]
    )
    human_metrics.update(
        {
            "decision_mode": "human_only",
            "model_version": "not_applicable",
            "agreement_rate": float("nan"),
            "override_rate": 0.0,
            "appropriate_override_rate": 0.0,
            "harmful_override_rate": 0.0,
            "escalation_rate": 0.0,
            "mean_review_time_seconds": float(human["review_time_seconds"].mean()),
            "high_confidence_acceptance_rate": float("nan"),
        }
    )
    rows.append(human_metrics)

    for version in config.MODEL_VERSIONS:
        frame = decisions[decisions["model_version"] == version].copy()
        model_metrics = binary_classification_metrics(
            frame["qualified_outcome"], frame["model_recommendation"], frame["model_score"]
        )
        model_metrics.update(
            {
                "decision_mode": "model_only",
                "model_version": version,
                "agreement_rate": float(frame["reviewer_agreement_flag"].mean()),
                "override_rate": float("nan"),
                "appropriate_override_rate": float("nan"),
                "harmful_override_rate": float("nan"),
                "escalation_rate": 0.0,
                "mean_review_time_seconds": 0.0,
                "high_confidence_acceptance_rate": float("nan"),
            }
        )
        rows.append(model_metrics)

        assisted_metrics = binary_classification_metrics(
            frame["qualified_outcome"],
            frame["assisted_final_decision"],
            frame["assisted_review_score"],
        )
        high_conf = frame[frame["model_confidence"] >= 0.70]
        assisted_metrics.update(
            {
                "decision_mode": "ai_assisted",
                "model_version": version,
                "agreement_rate": float(frame["reviewer_agreement_flag"].mean()),
                "override_rate": float(frame["override_flag"].mean()),
                "appropriate_override_rate": float(frame["appropriate_override_flag"].mean()),
                "harmful_override_rate": float(frame["harmful_override_flag"].mean()),
                "escalation_rate": float(frame["escalation_flag"].mean()),
                "mean_review_time_seconds": float(frame["review_time_seconds"].mean()),
                "high_confidence_acceptance_rate": float(
                    high_conf["high_confidence_acceptance_flag"].mean()
                ),
            }
        )
        rows.append(assisted_metrics)
    return pd.DataFrame(rows)


def override_by_confidence(decisions: pd.DataFrame) -> pd.DataFrame:
    """Summarize override quality by model confidence bin."""
    frame = decisions.copy()
    frame["confidence_bin"] = pd.cut(
        frame["model_confidence"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"],
        include_lowest=True,
    )
    rows = []
    for (version, confidence_bin), group in frame.groupby(["model_version", "confidence_bin"]):
        rows.append(
            {
                "model_version": version,
                "confidence_bin": str(confidence_bin),
                "n": len(group),
                "override_rate": float(group["override_flag"].mean()),
                "appropriate_override_rate": float(group["appropriate_override_flag"].mean()),
                "harmful_override_rate": float(group["harmful_override_flag"].mean()),
                "incorrect_high_confidence_acceptance_rate": float(
                    (
                        (group["model_confidence"] >= 0.70)
                        & (group["model_recommendation"] != group["qualified_outcome"])
                        & (group["assisted_final_decision"] == group["model_recommendation"])
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def override_by_group(
    decisions: pd.DataFrame, group_col: str = "intersection_group"
) -> pd.DataFrame:
    """Summarize override quality by subgroup or intersection."""
    rows = []
    for (version, group_value), group in decisions.groupby(["model_version", group_col]):
        rows.append(
            {
                "model_version": version,
                "attribute": group_col,
                "group": str(group_value),
                "n": len(group),
                "positive_outcomes": int(group["qualified_outcome"].sum()),
                "support_warning": support_warning(
                    len(group), int(group["qualified_outcome"].sum())
                ),
                "override_rate": float(group["override_flag"].mean()),
                "appropriate_override_rate": float(group["appropriate_override_flag"].mean()),
                "harmful_override_rate": float(group["harmful_override_flag"].mean()),
                "escalation_rate": float(group["escalation_flag"].mean()),
            }
        )
    return pd.DataFrame(rows)


def disagreement_matrix(decisions: pd.DataFrame) -> pd.DataFrame:
    """Return model recommendation by initial human decision counts."""
    rows = []
    for version, frame in decisions.groupby("model_version"):
        matrix = pd.crosstab(
            frame["human_initial_decision"],
            frame["model_recommendation"],
            rownames=["human_initial_decision"],
            colnames=["model_recommendation"],
        )
        for human_value in [0, 1]:
            for model_value in [0, 1]:
                rows.append(
                    {
                        "model_version": version,
                        "human_initial_decision": human_value,
                        "model_recommendation": model_value,
                        "n": int(matrix.get(model_value, pd.Series()).get(human_value, 0)),
                    }
                )
    return pd.DataFrame(rows)
