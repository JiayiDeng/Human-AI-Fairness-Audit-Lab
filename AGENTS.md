# Repository Instructions

## Mission
Build and maintain **Human-AI Fairness Audit Lab**, a public, portfolio-quality demonstration of how to evaluate a synthetic AI-assisted candidate-review workflow. The repository exists to demonstrate rigorous applied research, psychometrics, responsible-AI evaluation, reproducible engineering, and decision-ready communication.

## Non-negotiable boundaries
- Use only synthetic data generated in this repository. Never add real applicant, employee, client, HumRRO, AAMC, state-assessment, or other confidential data.
- This is an audit and research demonstration, not a hiring product. Do not present outputs as recommendations for real employment decisions.
- Do not claim legal compliance, discrimination, causation, or bias source attribution from a statistical disparity alone.
- Do not infer protected characteristics from names. Counterfactual identity-adjacent fields are synthetic stress-test fixtures only.
- The public app must run without an API key, login, external database, or paid service.
- Never commit secrets, credentials, personal data, or generated caches containing machine-specific paths.
- Do not invent live URLs, deployment status, test results, or completed work.

## Working method
- Read `PROJECT_SPEC.md` in full before significant work.
- For any multi-file feature, architecture change, or work expected to exceed roughly one hour, create or update an ExecPlan under `.agent/` using `.agent/PLANS.md`.
- Keep the ExecPlan current while working. Record decisions, completed milestones, validation evidence, and remaining risks.
- Prefer a working vertical slice over disconnected scaffolding.
- Make reasonable decisions independently. Ask the user only when a missing credential, irreversible external action, or genuinely ambiguous product decision blocks progress.
- Commit coherent milestones with descriptive messages. Do not commit broken code to the default branch.

## Required quality gates
Run all applicable checks before declaring a task complete:

```bash
python -m pytest -q
ruff check .
ruff format --check .
python scripts/validate_artifacts.py
```

Also smoke-test the app:

```bash
streamlit run app.py --server.headless true --server.port 8501
```

If a command is changed, update this file, `README.md`, and CI together.

## Technical conventions
- Python 3.11+; use type hints for public functions.
- Keep domain logic in `src/hai_audit/`; Streamlit pages should orchestrate rather than contain metric implementations.
- Use deterministic seeds. The canonical demo seed is `20260703`.
- Use pandas/NumPy, scikit-learn, Fairlearn, statsmodels where appropriate, DuckDB/SQL, Plotly, Streamlit, pytest, and GitHub Actions.
- Use `st.cache_data` or precomputed artifacts for expensive calculations. The deployed app should not recompute bootstrap analyses on every interaction.
- Use plain-language labels and tooltips. Avoid presenting a single fairness metric as universally correct.
- Every chart must have a descriptive title, axis labels, source/method note, and a nearby plain-language interpretation.
- Do not use color alone to indicate pass/fail. Ensure readable contrast and usable keyboard navigation where Streamlit allows it.
- Write small pure functions for metrics and simulations. Add regression tests when changing behavior.

## Statistical standards
- Always report sample size for subgroup results.
- Suppress or visibly warn on unstable group estimates using configured minimum counts.
- Include uncertainty for key group gaps using deterministic bootstrap confidence intervals.
- Distinguish outcome disparity, model error disparity, calibration, and workflow effects.
- Treat the four-fifths ratio only as a diagnostic screen, not a legal conclusion.
- Explicitly state the reference group and threshold for ratio/difference metrics.
- Do not over-interpret synthetic findings as evidence about real populations.

## Documentation required for material changes
Keep these artifacts accurate:
- `README.md`
- `docs/FAIRNESS_TEST_PLAN.md`
- `docs/DATASET_CARD.md`
- `docs/MODEL_CARD.md`
- `docs/AUDIT_REPORT.md`
- `docs/MONITORING_PLAN.md`
- `docs/DECISION_LOG.md`
- `docs/LIMITATIONS.md`

## Definition of done
A feature is done only when implementation, tests, documentation, and app presentation agree; CI passes; the app smoke test works; and no placeholder claims remain except clearly marked GitHub/live-demo URLs that require the user's external deployment step.
