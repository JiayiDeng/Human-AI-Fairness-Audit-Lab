"""Human-AI workflow summaries."""

from __future__ import annotations

import pandas as pd

from hai_audit import config
from hai_audit.metrics import binary_classification_metrics, safe_divide, support_warning


def workflow_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    """Summarize human-only, model-only, and assisted workflow quality/workload."""
    rows = []
    human = decisions[decisions["model_version"] == config.MODEL_V1].copy()
    human_metrics = binary_classification_metrics(
        human["qualified_outcome"], human["human_final_decision"], None
    )
    human_metrics.update(
        {
            "decision_mode": "human_only",
            "model_version": "not_applicable",
            "agreement_rate": float("nan"),
            "override_rate": 0.0,
            "override_rate_all_cases": 0.0,
            "appropriate_override_rate": 0.0,
            "appropriate_override_rate_all_cases": 0.0,
            "harmful_override_rate": 0.0,
            "harmful_override_rate_all_cases": 0.0,
            "appropriate_override_share_of_overrides": float("nan"),
            "appropriate_share_among_overrides": float("nan"),
            "harmful_override_share_of_overrides": float("nan"),
            "harmful_share_among_overrides": float("nan"),
            "net_corrections_per_100_cases": 0.0,
            "escalation_rate": 0.0,
            "mean_review_time_seconds": float(
                human.get("human_review_time_seconds", human["review_time_seconds"]).mean()
            ),
            "high_confidence_acceptance_rate": float("nan"),
            "high_confidence_disagreement_count": float("nan"),
            "incorrect_model_acceptance_among_high_confidence_disagreements": float("nan"),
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
                "override_rate_all_cases": float("nan"),
                "appropriate_override_rate": float("nan"),
                "appropriate_override_rate_all_cases": float("nan"),
                "harmful_override_rate": float("nan"),
                "harmful_override_rate_all_cases": float("nan"),
                "appropriate_override_share_of_overrides": float("nan"),
                "appropriate_share_among_overrides": float("nan"),
                "harmful_override_share_of_overrides": float("nan"),
                "harmful_share_among_overrides": float("nan"),
                "net_corrections_per_100_cases": float("nan"),
                "escalation_rate": 0.0,
                "mean_review_time_seconds": 0.0,
                "high_confidence_acceptance_rate": float("nan"),
                "high_confidence_disagreement_count": float("nan"),
                "incorrect_model_acceptance_among_high_confidence_disagreements": float("nan"),
            }
        )
        rows.append(model_metrics)

        assisted_metrics = binary_classification_metrics(
            frame["qualified_outcome"],
            frame["assisted_policy_decision"],
            None,
        )
        high_conf = frame[frame["model_confidence"] >= config.HIGH_CONFIDENCE_THRESHOLD]
        override_count = float(frame["override_flag"].sum())
        n_cases = float(len(frame))
        appropriate_count = float(frame["appropriate_override_flag"].sum())
        harmful_count = float(frame["harmful_override_flag"].sum())
        high_confidence_disagreement = (
            frame["model_confidence"] >= config.HIGH_CONFIDENCE_THRESHOLD
        ) & (frame["model_recommendation"] != frame["human_initial_decision"])
        incorrect_model_acceptance = (
            high_confidence_disagreement
            & (frame["model_recommendation"] != frame["qualified_outcome"])
            & (frame["assisted_policy_decision"] == frame["model_recommendation"])
        )
        assisted_metrics.update(
            {
                "decision_mode": "ai_assisted",
                "model_version": version,
                "agreement_rate": float(frame["reviewer_agreement_flag"].mean()),
                "override_rate": float(frame["override_flag"].mean()),
                "override_rate_all_cases": safe_divide(override_count, n_cases),
                "appropriate_override_rate": float(frame["appropriate_override_flag"].mean()),
                "appropriate_override_rate_all_cases": safe_divide(appropriate_count, n_cases),
                "harmful_override_rate": float(frame["harmful_override_flag"].mean()),
                "harmful_override_rate_all_cases": safe_divide(harmful_count, n_cases),
                "appropriate_override_share_of_overrides": safe_divide(
                    appropriate_count, override_count
                ),
                "appropriate_share_among_overrides": safe_divide(appropriate_count, override_count),
                "harmful_override_share_of_overrides": safe_divide(harmful_count, override_count),
                "harmful_share_among_overrides": safe_divide(harmful_count, override_count),
                "net_corrections_per_100_cases": safe_divide(
                    appropriate_count - harmful_count, n_cases
                )
                * 100,
                "escalation_rate": float(frame["escalation_flag"].mean()),
                "mean_review_time_seconds": float(frame["review_time_seconds"].mean()),
                "high_confidence_acceptance_rate": float(
                    high_conf["high_confidence_acceptance_flag"].mean()
                ),
                "high_confidence_disagreement_count": int(high_confidence_disagreement.sum()),
                "incorrect_model_acceptance_among_high_confidence_disagreements": safe_divide(
                    float(incorrect_model_acceptance.sum()),
                    float(high_confidence_disagreement.sum()),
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
        high_confidence = group["model_confidence"] >= config.HIGH_CONFIDENCE_THRESHOLD
        incorrect_high_confidence_acceptance = (
            high_confidence
            & (group["model_recommendation"] != group["qualified_outcome"])
            & (group["assisted_policy_decision"] == group["model_recommendation"])
        )
        incorrect_high_confidence_acceptance_count = int(incorrect_high_confidence_acceptance.sum())
        high_confidence_n = int(high_confidence.sum())
        override_count = float(group["override_flag"].sum())
        appropriate_count = float(group["appropriate_override_flag"].sum())
        harmful_count = float(group["harmful_override_flag"].sum())
        rows.append(
            {
                "model_version": version,
                "confidence_bin": str(confidence_bin),
                "n": len(group),
                "high_confidence_n": high_confidence_n,
                "override_rate": float(group["override_flag"].mean()),
                "override_rate_all_cases": float(group["override_flag"].mean()),
                "appropriate_override_rate": float(group["appropriate_override_flag"].mean()),
                "appropriate_override_rate_all_cases": float(
                    group["appropriate_override_flag"].mean()
                ),
                "harmful_override_rate": float(group["harmful_override_flag"].mean()),
                "harmful_override_rate_all_cases": float(group["harmful_override_flag"].mean()),
                "appropriate_share_among_overrides": safe_divide(appropriate_count, override_count),
                "harmful_share_among_overrides": safe_divide(harmful_count, override_count),
                "net_corrections_per_100_cases": safe_divide(
                    appropriate_count - harmful_count, float(len(group))
                )
                * 100,
                "incorrect_high_confidence_acceptance_count": (
                    incorrect_high_confidence_acceptance_count
                ),
                "incorrect_high_confidence_acceptance_rate": safe_divide(
                    float(incorrect_high_confidence_acceptance_count), float(high_confidence_n)
                ),
                "incorrect_high_confidence_acceptance_share_of_bin": safe_divide(
                    float(incorrect_high_confidence_acceptance_count), float(len(group))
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
        override_count = float(group["override_flag"].sum())
        appropriate_count = float(group["appropriate_override_flag"].sum())
        harmful_count = float(group["harmful_override_flag"].sum())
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
                "override_rate_all_cases": float(group["override_flag"].mean()),
                "appropriate_override_rate": float(group["appropriate_override_flag"].mean()),
                "appropriate_override_rate_all_cases": float(
                    group["appropriate_override_flag"].mean()
                ),
                "harmful_override_rate": float(group["harmful_override_flag"].mean()),
                "harmful_override_rate_all_cases": float(group["harmful_override_flag"].mean()),
                "appropriate_override_share_of_overrides": safe_divide(
                    appropriate_count,
                    override_count,
                ),
                "appropriate_share_among_overrides": safe_divide(
                    appropriate_count,
                    override_count,
                ),
                "harmful_override_share_of_overrides": safe_divide(
                    harmful_count,
                    override_count,
                ),
                "harmful_share_among_overrides": safe_divide(
                    harmful_count,
                    override_count,
                ),
                "net_corrections_per_100_cases": safe_divide(
                    appropriate_count - harmful_count,
                    float(len(group)),
                )
                * 100,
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
