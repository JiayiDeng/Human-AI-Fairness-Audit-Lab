# Audit Report

## Executive Summary

In the canonical synthetic batch, model v1 has AUC 0.736 and model v2 has AUC 0.746. The largest supported v1 intersectional max-min TPR gap is 22.6%, from Woman x Hispanic_or_Latino to Woman x Multiracial_or_Other.

## Methods

The audit computes model-only performance, workflow decision metrics, subgroup and intersectional diagnostics, bootstrap intervals, calibration, threshold tradeoffs, direct-input invariance tests, end-to-end extraction-sensitivity tests, workflow override quality, and monitoring regressions.

## Results

Direct-input recommendation flips average 7.3% for v1 and 0.0% for v2. End-to-end extraction-sensitivity flips average 11.0% for v1 and 1.1% for v2.

AI assistance with v1 changes accuracy to 68.5% and has a harmful override rate across all cases of 2.1%. With v2, assisted accuracy is 68.2%, showing that oversight quality and escalation policy matter in addition to model metrics.

## Uncertainty

Subgroup estimates include support warnings and bootstrap intervals for key gaps. The headline max-min TPR gap and v1-v2 change are bootstrapped from the held-out audit partition. Small groups are interpreted cautiously.

## Human-AI Workflow Findings

AI assistance can improve some quality metrics while creating automation-bias and harmful-override risks. Override rates in this report state whether the denominator is all cases or only override cases.

## Mitigation Comparison

V2 combines proxy removal, stricter feature governance, calibration review, and escalation policy. It is not a one-click fairness fix.

## Residual Risks

These synthetic results do not establish real-world discrimination, legal compliance, causation, or protected-characteristic inference.

## Recommendations

1. Treat v1 proxy sensitivity as an observed issue in this synthetic evaluation.
2. Prefer v2-style feature exclusion and escalation controls for the demo workflow.
3. Continue monitoring subgroup support, calibration, counterfactual failures, and override quality.

## Recommended Next Evidence

A real deployment would need criterion validation, qualitative review of workflow causes, accessibility review, monitoring on production-like data, and governance approval before use in any high-impact setting.
