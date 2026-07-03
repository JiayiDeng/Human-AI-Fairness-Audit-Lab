# ExecPlan: Build Human-AI Fairness Audit Lab

## 1. Goal and User-Visible Outcome

Build a public, portfolio-quality Streamlit demonstration of a synthetic AI-assisted candidate-review audit. A reviewer should be able to run the repository locally, inspect deterministic synthetic data and artifacts, walk through seven Streamlit pages in roughly three minutes, and verify that implementation, tests, documentation, and app narratives agree.

Done means:

- deterministic synthetic data are generated with canonical seed `20260703`;
- model v1, model v2, human-only, model-only, and AI-assisted workflows are computed from real calculations;
- subgroup, intersectional, calibration, threshold, counterfactual, human-AI workflow, monitoring, and mitigation artifacts are precomputed;
- the Streamlit app runs without API keys, logins, external databases, paid services, or live data;
- documentation states the synthetic, non-hiring, non-legal nature of the demo;
- required quality gates are run and recorded here with actual outcomes.

## 2. Current Repository State

Inspection performed on July 3, 2026.

- Working directory: `/Users/jiayideng/Desktop/Research/Human-AI-Fairness-Audit-Lab`.
- Git branch: `main`.
- Git status: no commits yet; untracked files are `.DS_Store`, `.agent/`, `AGENTS.md`, and `PROJECT_SPEC.md`.
- Remote: `origin` is `https://github.com/JiayiDeng/Human-AI-Fairness-Audit-Lab.git` for fetch and push.
- `git status --short --branch` reports `## No commits yet on main...origin/main [gone]`, so local default branch has no commit history and the tracked remote branch is absent or unavailable locally.
- Existing tracked-intent files: `AGENTS.md`, `PROJECT_SPEC.md`, `.agent/PLANS.md`.
- Existing hidden file `.DS_Store` must not be committed; add `.gitignore`.
- System `python` is absent. System `python3` is Python 3.9.6, below the project target.
- Bundled Codex runtime Python exists at `/Users/jiayideng/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3` and is Python 3.12.13.
- Bundled runtime currently lacks required project packages such as scikit-learn and Fairlearn; create `requirements.txt` and install into a project environment before validation.
- `streamlit` is not currently on `PATH`.

## 3. Scope

Required work:

- scaffold the repository structure from `PROJECT_SPEC.md`;
- implement deterministic data generation, model simulation, reviewer simulation, typed validation, and DuckDB data-quality checks;
- implement metrics, uncertainty, calibration, counterfactual testing, human-AI workflow analysis, monitoring, mitigation comparison, and reporting artifacts under `src/hai_audit/`;
- create generation/build/validation/smoke scripts;
- build all Streamlit pages with thin orchestration and computed artifacts;
- create all required documentation artifacts and keep them consistent with canonical artifacts;
- add at least 25 meaningful tests, including independent metric checks and counterfactual integrity checks;
- add CI and Streamlit Community Cloud readiness;
- commit coherent milestones if permissions allow.

Optional enhancements if time and stability allow:

- local app screenshot artifact after visual smoke testing;
- Makefile convenience targets;
- Dockerfile or Render config only if it does not distract from Streamlit Community Cloud readiness.

Explicit non-goals:

- no real applicant, employee, client, employer, or confidential data;
- no live model/provider calls;
- no deployment claim unless a real public URL is verified;
- no legal-compliance, discrimination, causation, or real-world demographic claims;
- no real identity inference from names or other fixtures.

## 4. Architecture and Data Flow

Planned files:

- `src/hai_audit/config.py`: canonical seed, thresholds, categories, feature manifests, artifact paths, monitoring controls.
- `src/hai_audit/schemas.py`: required columns, allowed categories, artifact schemas.
- `src/hai_audit/data_generation.py`: 2,400-applicant synthetic generator and monitoring-batch generator.
- `src/hai_audit/model_simulation.py`: model v1/v2 scoring pipelines, mitigation variants, rationale templates, score manifests.
- `src/hai_audit/reviewer_simulation.py`: human-only and AI-assisted review decisions, overrides, escalation, timing, agreement.
- `src/hai_audit/metrics.py`: overall, group, intersectional, and threshold metrics.
- `src/hai_audit/uncertainty.py`: deterministic stratified bootstrap intervals and support warnings.
- `src/hai_audit/calibration.py`: reliability bins, Brier score, expected calibration error, threshold curves.
- `src/hai_audit/counterfactuals.py`: deterministic paired stress tests and integrity validation.
- `src/hai_audit/human_ai.py`: workflow summaries, override quality, disagreement matrices, automation-bias diagnostics.
- `src/hai_audit/monitoring.py`: baseline/current comparisons, drift and regression checks, mitigation comparison.
- `src/hai_audit/reporting.py`: artifact assembly and narrative snippets generated from computed results.
- `src/hai_audit/validation.py`: schema and DuckDB SQL checks.
- `src/hai_audit/ui.py`: shared Streamlit loading, formatting, chart helpers, disclosure banner.
- `scripts/generate_demo_data.py`: writes synthetic datasets to `data/raw_synthetic/` and `data/processed/`.
- `scripts/build_artifacts.py`: precomputes metrics, bootstrap intervals, counterfactuals, monitoring reports, downloadable scorecards.
- `scripts/validate_artifacts.py`: validates artifact presence, schema, no unsupported placeholders, and consistency.
- `scripts/smoke_test_app.py`: local import/app availability smoke helper.
- `app.py` and `pages/*.py`: thin Streamlit presentation layer.

Data flow:

1. `generate_demo_data.py` creates applicant records from job-relevant evidence, audit-only protected attributes, and synthetic proxy fixtures.
2. Model v1 intentionally includes proxy sensitivity; model v2 removes/reduces those pathways and improves missing-data/calibration behavior.
3. Reviewer simulation creates human-only and AI-assisted decisions from job evidence, model outputs, anchoring, escalation, and override rules.
4. Data validation confirms schemas, score ranges, row counts, allowed categories, protected-field exclusion from feature manifests, and SQL checks.
5. `build_artifacts.py` computes expensive bootstrap, calibration, threshold, counterfactual, workflow, monitoring, mitigation, narrative, and report artifacts offline.
6. Streamlit reads committed data/artifacts through cached loaders and presents pages without recomputing expensive bootstrap analyses.

## 5. Statistical Design

Synthetic estimands:

- selection rate, accuracy, precision, recall/TPR, FPR, FNR, specificity, NPV, ROC AUC, Brier score, and log loss for each decision mode where applicable;
- subgroup and intersectional gaps for selection rate, TPR, FPR, FNR, precision, Brier score, and calibration summaries;
- counterfactual mean absolute score change, 95th percentile score change, recommendation flip rate, confidence change, and rationale-template changes by fixture dimension;
- workflow metrics including agreement, override rate, appropriate/harmful override rates, escalation rate, high-confidence acceptance, and review time;
- monitoring regression status against configurable project thresholds.

Reference and support rules:

- default reference group for ratios is the group with highest selection rate for the selected metric context, and it is labeled explicitly;
- user-facing text treats the four-fifths ratio as a diagnostic screen, not a legal conclusion;
- warn when group `n < 50` or positive synthetic outcomes `< 20`;
- show sample size with subgroup/intersectional estimates;
- avoid green pass/fail fairness labels based on one metric.

Uncertainty:

- deterministic stratified bootstrap intervals for key differences and ratios;
- default artifact-generation bootstrap replicates: 500;
- tests use a smaller replicate count for speed while checking reproducibility and finite intervals.

Interpretation boundaries:

- synthetic labels are simulated outcomes, not validated real job performance criteria;
- protected attributes do not directly cause latent qualification in the generator;
- proxy and measurement mechanisms are intentionally embedded to make auditable failure modes visible;
- counterfactual fixtures are controlled stress tests, not real-world causal estimates.

## 6. Milestones

### Milestone 1: Scaffold and Vertical Slice

Files to create or modify:

- project metadata: `.gitignore`, `pyproject.toml`, `requirements.txt`, `README.md`, `LICENSE`, `SECURITY.md`;
- package scaffold in `src/hai_audit/`;
- scripts: `generate_demo_data.py`, `build_artifacts.py`, `validate_artifacts.py`, `smoke_test_app.py`;
- initial `app.py`, one or more pages, `.streamlit/config.toml`;
- initial tests and `.github/workflows/ci.yml`.

Implementation details:

- implement synthetic applicants, v1/v2 scoring, and three decision modes;
- compute initial headline artifacts;
- make the app show computed headline metrics and the required disclosure.

Commands:

- create/install project environment;
- `python scripts/generate_demo_data.py`;
- `python scripts/build_artifacts.py`;
- `python -m pytest -q`;
- `streamlit run app.py --server.headless true --server.port 8501`.

Expected observable result:

- app runs locally and displays computed v1/v2 headline metrics from deterministic synthetic data.

Fallback notes:

- if dependency installation is blocked by network restrictions, request approval for the install command and record the outcome.

### Milestone 2: Audit Methods

Files to create or modify:

- `metrics.py`, `uncertainty.py`, `calibration.py`, `counterfactuals.py`, `human_ai.py`;
- pages 2 through 6;
- tests for metrics, uncertainty, calibration, counterfactuals, human-AI workflow, and SQL checks.

Implementation details:

- complete subgroup and intersectional metrics;
- implement deterministic bootstrap intervals;
- implement calibration/reliability analysis and threshold curves;
- implement paired counterfactual suite and integrity checks;
- implement workflow, override, disagreement, and automation-bias diagnostics.

Commands:

- `python scripts/build_artifacts.py`;
- `python -m pytest -q`;
- `ruff check .`;
- `ruff format --check .`.

Expected observable result:

- analytical pages work from artifacts, and critical calculations have independent tests.

### Milestone 3: Monitoring, Mitigations, and Documentation

Files to create or modify:

- `monitoring.py`, `reporting.py`, page 7;
- `docs/FAIRNESS_TEST_PLAN.md`, `docs/DATASET_CARD.md`, `docs/MODEL_CARD.md`, `docs/AUDIT_REPORT.md`, `docs/MONITORING_PLAN.md`, `docs/DECISION_LOG.md`, `docs/LIMITATIONS.md`, `docs/THREE_MINUTE_DEMO.md`;
- `data/README.md`;
- artifact validator enhancements.

Implementation details:

- simulated current monitoring batch and machine-readable regression report;
- mitigation comparison across v1 baseline, proxy removal, missing-data improvement, calibration, escalation band, and v2 combined;
- generated narrative snippets using computed artifacts;
- documentation aligned to actual canonical results.

Commands:

- `python scripts/validate_artifacts.py`;
- `python -m pytest -q`;
- lint/format checks.

Expected observable result:

- documentation, generated artifacts, and app presentation agree.

### Milestone 4: Polish and Deployment Readiness

Files to create or modify:

- visual polish in app/pages/UI helpers;
- README deployment section;
- CI finalization;
- optional screenshot only if actually created.

Implementation details:

- inspect pages for clipping, unsupported claims, unstable metrics, and inconsistent labels;
- ensure Streamlit Community Cloud uses `app.py`, no secrets, and committed artifacts;
- run final required commands and smoke test;
- commit coherent milestones if local git permissions allow.

Commands:

- `python scripts/generate_demo_data.py`;
- `python scripts/build_artifacts.py`;
- `python -m pytest -q`;
- `ruff check .`;
- `ruff format --check .`;
- `python scripts/validate_artifacts.py`;
- `streamlit run app.py --server.headless true --server.port 8501`.

Expected observable result:

- deploy-ready repository with honest handoff and no fabricated live URL.

## 7. Progress Log

- [x] 2026-07-03: Read `AGENTS.md`, `PROJECT_SPEC.md`, and `.agent/PLANS.md` completely.
- [x] 2026-07-03: Inspected repository files, git status, branch, remotes, and runtime availability.
- [x] 2026-07-03: Created this ExecPlan before implementation code.
- [x] Milestone 1 complete: scaffold, deterministic generation, v1/v2 scoring, reviewer workflow, app shell, tests, and CI are implemented.
- [x] Milestone 2 complete: subgroup/intersectional metrics, uncertainty, calibration, threshold, counterfactual, and human-AI workflow analyses are implemented and covered by tests.
- [x] Milestone 3 complete: monitoring/regression checks, mitigation comparison, generated docs, scorecard, and artifact validator are implemented.
- [x] Milestone 4 complete: app render inspection, responsive smoke checks, README/deployment readiness, quality gates, and local Streamlit smoke test are complete.
- [x] 2026-07-03: Statistical QA subagent found monitoring/counterfactual/support-warning/uncertainty issues; fixes were implemented and regenerated artifacts passed validation.
- [x] 2026-07-03: Browser inspection verified all Streamlit pages render with disclosure and no Streamlit exceptions; narrow viewport smoke found no obvious text overflow in key controls/headings.
- [x] 2026-07-03: Independent release-candidate audit completed in `.agent/EXEC_PLAN_RELEASE_AUDIT.md`; medium-severity workflow, monitoring, denominator, and uncertainty issues were fixed with regenerated artifacts and tests.

## 8. Decisions and Discoveries

- Use the bundled Python 3.12.13 runtime for local validation because system `python3` is 3.9.6 and `python` is absent.
- Add `.gitignore` to keep `.DS_Store`, virtual environments, caches, and machine-local files out of commits.
- Preserve `origin` remote configuration and avoid claiming deployment until a real public URL is verified.
- Commit generated data/artifacts if file sizes remain reasonable so Streamlit Community Cloud loads quickly.
- Keep Streamlit pages thin; all calculations belong in `src/hai_audit/`.
- Monitoring counterfactual regression now compares v2 baseline counterfactual flips with v2 current-batch counterfactual flips; v1-v2 comparison remains in the counterfactual page, not the monitoring regression check.
- Threshold and workflow subgroup artifacts now label unstable small groups, and threshold gap curves use supported groups when possible.
- Headline artifacts distinguish TPR difference to the selection-rate reference group from supported max-min TPR gap reduction.
- Release audit fixes added final assisted-score consistency after escalation/automation acceptance, a separate human-only review-time proxy, explicit automation-bias denominators, support-violation threshold semantics, true outcome-stratified bootstrap intervals, and an actual scoring-path leakage regression test for audit-only fields.

## 9. Validation Evidence

Commands run so far:

- `pwd` -> `/Users/jiayideng/Desktop/Research/Human-AI-Fairness-Audit-Lab`.
- `cat AGENTS.md` -> read successfully.
- `cat PROJECT_SPEC.md` -> read successfully.
- `cat .agent/PLANS.md` -> read successfully.
- `git status --short --branch` -> no commits yet on `main`, `origin/main` gone, untracked files present.
- `git remote -v` -> `origin` fetch/push URL is `https://github.com/JiayiDeng/Human-AI-Fairness-Audit-Lab.git`.
- `git branch --show-current` -> `main`.
- `rg --files` -> only visible files are `AGENTS.md` and `PROJECT_SPEC.md`.
- `find .agent -maxdepth 3 -type f -print` -> `.agent/PLANS.md`.
- `git log --oneline --decorate --all --max-count=10` -> no commits returned.
- `python --version` -> command not found.
- `python3 --version` -> Python 3.9.6.
- bundled Python version -> Python 3.12.13.
- bundled imports for `sklearn` and `fairlearn` -> not installed yet.

Required validation to run before completion:

Final validation run with `.venv` Python 3.12:

- `.venv/bin/python scripts/generate_demo_data.py` -> passed; generated 2,400 baseline applicants, 4,800 decision rows, and 800 monitoring applicants.
- `.venv/bin/python scripts/build_artifacts.py` -> passed; built metrics, monitoring, counterfactual, scorecard, and generated documentation artifacts.
- `.venv/bin/python -m pytest -q` -> passed; 35 tests passed.
- `.venv/bin/ruff check .` -> passed.
- `.venv/bin/ruff format --check .` -> passed; 38 files already formatted.
- `.venv/bin/python scripts/validate_artifacts.py` -> passed; artifact validation passed.
- `.venv/bin/streamlit run app.py --server.headless true --server.port 8501` -> passed with escalated localhost bind permission; server started on `http://localhost:8501`.
- Browser render smoke -> passed; home page and all seven page routes rendered with disclosure and no Streamlit exceptions. Final home-page smoke had no console warnings after replacing deprecated `use_container_width` calls.
- `git commit -m "Build synthetic human-AI fairness audit lab"` -> passed; local commit `3e076cc` on branch `codex/build-audit-lab`.
- `git push -u origin codex/build-audit-lab` -> failed because HTTPS GitHub authentication was unavailable: `could not read Username for 'https://github.com': Device not configured`.
- Post-build release audit final validation: `.venv/bin/python scripts/generate_demo_data.py`, `.venv/bin/python scripts/build_artifacts.py`, `.venv/bin/python -m pytest -q` (`38 passed in 6.84s`), `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .`, `.venv/bin/python scripts/validate_artifacts.py`, `.venv/bin/python scripts/smoke_test_app.py`, local Streamlit launch, default and 390x844 browser page smoke, and privacy/fake-URL scans all completed as recorded in `.agent/EXEC_PLAN_RELEASE_AUDIT.md`.

## 10. Remaining Risks and Handoff

Known risks:

- dependency installation required approved network access and succeeded in `.venv`;
- full artifact build is intentionally slower because 500-replicate bootstrap intervals and paired counterfactual suites are precomputed offline;
- pushing to GitHub and external Streamlit deployment still require user authentication, so the repository is locally committed and deploy-ready but no remote branch or live URL is claimed.
- post-audit recommendation is ready with stated limitations: no external deployment or remote CI run verified, local `python` is unavailable on this host, full artifact rebuild is offline and multi-minute, and wide dataframes rely on horizontal scrolling.

Next action:

- commit the completed build on a review branch if repository permissions allow, then perform the user's one-time Streamlit Community Cloud deployment step.
