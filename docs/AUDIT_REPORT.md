# Audit Report

## Executive Summary

In the canonical synthetic batch, model v1 has AUC 0.730 and model v2 has AUC 0.737. The largest supported v1 intersectional TPR difference is -19.3% for Nonbinary x White relative to Man x White.

## Methods

The audit computes overall performance, subgroup and intersectional metrics, bootstrap intervals, calibration, threshold tradeoffs, counterfactual fixture tests, workflow override quality, and monitoring regressions.

## Results

V1 counterfactual recommendation flips average 9.6% across fixture dimensions, compared with 0.0% for v2.

AI assistance with v1 changes accuracy to 67.0% and has a harmful override rate of 2.6%. With v2, assisted accuracy is 66.7%, showing that oversight quality and escalation policy matter in addition to model metrics.

## Uncertainty

Subgroup estimates include support warnings and bootstrap intervals for key gaps. Small groups are interpreted cautiously.

## Human-AI Workflow Findings

AI assistance can improve some quality metrics while creating automation-bias and harmful-override risks.

## Mitigation Comparison

V2 combines proxy removal, milder missing-data handling, calibration, and escalation policy. It is not a one-click fairness fix.

## Residual Risks

These synthetic results do not establish real-world discrimination, legal compliance, causation, or protected-characteristic inference.

## Recommendations

1. Treat v1 proxy sensitivity as an observed issue in this synthetic evaluation.
2. Prefer v2-style feature exclusion and escalation controls for the demo workflow.
3. Continue monitoring subgroup support, calibration, counterfactual failures, and override quality.

## Recommended Next Evidence

A real deployment would need criterion validation, qualitative review of workflow causes, accessibility review, monitoring on production-like data, and governance approval before use in any high-impact setting.
