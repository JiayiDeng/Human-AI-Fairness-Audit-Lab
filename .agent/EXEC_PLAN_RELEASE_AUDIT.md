# ExecPlan: Release-Candidate Audit

Historical note: this release-candidate audit was created before the v2 methodological review branch. Its findings were useful starting context, but the active release record for the current branch is `.agent/EXEC_PLAN_REVIEW_V2.md`.

## 1. Goal and user-visible outcome

Independently audit the Human-AI Fairness Audit Lab release candidate, verify claims against code and generated artifacts, fix high- and medium-severity issues, add regression coverage, update documentation, and provide an evidence-based release recommendation.

The reviewer can verify completion by reading this plan, inspecting the changed files, and rerunning the exact validation commands recorded in the Validation Evidence section.

## 2. Current repository state

- Working directory: `/Users/jiayideng/Desktop/Research/Human-AI-Fairness-Audit-Lab`.
- Branch at audit start: `codex/build-audit-lab`.
- `AGENTS.md`, `PROJECT_SPEC.md`, `.agent/PLANS.md`, and `.agent/EXEC_PLAN_BUILD.md` were read before edits.
- The build plan claims the lab is complete; this audit treats those claims as unverified until checked against source, tests, artifacts, docs, and command output.
- Source modules exist under `src/hai_audit/`; Streamlit pages use shared renderers in `src/hai_audit/views.py`; generated artifacts and docs are committed.

## 3. Scope

Required:

- Audit statistical metric definitions, denominators, reference groups, uncertainty intervals, calibration, threshold analysis, and workflow comparisons.
- Check protected/audit-only field exclusion from model feature manifests and scoring paths.
- Check counterfactual pair integrity and non-causal interpretation language.
- Check override, appropriate override, harmful override, escalation, agreement, and automation-bias flag consistency.
- Verify reproducibility from canonical seed `20260703`.
- Inspect tests for brittle or insufficient assertions and add regression tests for material gaps.
- Review Streamlit usability, labels, accessibility, performance, and three-minute-demo readiness.
- Check README, cards, audit report, monitoring plan, decision log, limitations, artifacts, and app for consistency.
- Check privacy/security, fake URLs, secrets, confidential data, and deployment readiness.
- Run the required quality gates and record exact results.

Non-goals:

- Do not rewrite sound implementation purely for style.
- Do not tune synthetic results only to improve presentation.
- Do not claim external deployment or CI status that was not verified.

## 4. Architecture and data flow

The release candidate uses this flow:

1. `scripts/generate_demo_data.py` builds synthetic baseline and monitoring applicant batches, scores v1/v2 models, simulates reviewer decisions, writes processed data, feature manifest, data dictionary, and SQL checks.
2. `scripts/build_artifacts.py` reads processed data, computes metrics, uncertainty, calibration, threshold curves, counterfactuals, workflow summaries, monitoring checks, mitigation comparisons, scorecards, and generated documentation.
3. `scripts/validate_artifacts.py` validates schemas, SQL checks, counterfactual integrity, required artifact presence, scorecard keys, and documentation sections.
4. `app.py` and `pages/*.py` load precomputed artifacts through cached helpers and render the Streamlit app.

## 5. Statistical design

Audit focus:

- Binary metrics must use the synthetic outcome as denominator source: TPR/FNR over positives, FPR/specificity over negatives, precision/NPV over selected/non-selected predicted groups.
- Group ratios/differences must label the reference group and distinguish target-vs-reference differences from max-min supported gaps.
- Support warnings must use configured `MIN_GROUP_N` and `MIN_POSITIVE_OUTCOMES`.
- Bootstrap intervals must be deterministic and must not silently report intervals for undefined estimands.
- Threshold curves must recompute decisions at each threshold and use supported groups where possible for max-min gap summaries.
- Calibration bins and expected calibration error must use documented binning and display sample size.
- Counterfactual pairs may differ only in the declared fixture field before downstream scoring.
- Workflow flags must be internally consistent and rates must have clear denominators.

## 6. Milestones

### Milestone 1: Independent Read and Baseline Checks

Files to read:

- `AGENTS.md`, `PROJECT_SPEC.md`, `.agent/EXEC_PLAN_BUILD.md`
- all `src/hai_audit/*.py`, `scripts/*.py`, `app.py`, `pages/*.py`
- all `tests/*.py`, docs, and generated artifact schemas/key values

Commands:

- `git status --short --branch`
- required quality gates before edits, as feasible

Expected observable result:

- A concrete list of verified issues or a defensible finding of no material issues.

### Milestone 2: Fix Material Issues

Files to modify:

- Only files implicated by high- or medium-severity findings.
- Add or update focused regression tests.
- Update generated docs/artifacts if claims or metrics change.

Expected observable result:

- Bugs or misleading labels are fixed and covered by tests.

### Milestone 3: Regenerate and Validate

Commands:

- `python scripts/generate_demo_data.py`
- `python scripts/build_artifacts.py`
- `python -m pytest -q`
- `ruff check .`
- `ruff format --check .`
- `python scripts/validate_artifacts.py`
- `streamlit run app.py --server.headless true --server.port 8501`

Expected observable result:

- Quality gates pass or any failures are explicitly recorded with impact.

## 7. Progress log

- [x] 2026-07-03: Read repository instructions, full project spec, active build ExecPlan, repository file map, CI, and project metadata.
- [x] 2026-07-03: Began source inspection across generation, scoring, reviewer workflow, metrics, uncertainty, calibration, counterfactuals, monitoring, reporting, validation, and Streamlit renderers.
- [x] 2026-07-03: Read tests, generated documentation, generated artifacts, CI config, Streamlit pages, and security/data docs.
- [x] 2026-07-03: Ran baseline generation, artifact build, pytest, Ruff, format check, and artifact validation before fixes.
- [x] 2026-07-03: Found and fixed medium-severity release issues in workflow score consistency, review-time denominators, automation-bias denominators, monitoring support-check thresholds, and bootstrap stratification.
- [x] 2026-07-03: Added focused regression tests for actual scoring leakage, assisted score/decision consistency, stratified bootstrap preservation, automation-bias denominator columns, and monitoring support threshold semantics.
- [x] 2026-07-03: Regenerated synthetic data, artifacts, and generated docs from seed `20260703`.
- [x] 2026-07-03: Completed final validation gates, browser smoke testing, and privacy/fake-URL hygiene scan.

## 8. Decisions and discoveries

- Keep this audit in a separate ExecPlan rather than overwriting the original build plan.
- Treat the previous plan's command outcomes as historical notes only; this audit will record fresh command output.
- Local host caveat: `python` is not available on this machine and system `python3` is Python 3.9.6, below the repo requirement. All final validation used `.venv/bin/python` from Python 3.12.13.
- Medium issue fixed: `assisted_review_score` previously stored the pre-escalation assisted score even when escalation or automation-acceptance changed the final assisted decision. It now stores the final score used for the final assisted threshold decision; regenerated decisions have zero score/decision mismatches.
- Medium issue fixed: human-only workflow timing previously reused model-dependent assisted review time. A separate `human_review_time_seconds` field now supports human-only workflow summaries.
- Medium issue fixed: `incorrect_high_confidence_acceptance_rate` in `override_by_confidence` used the full confidence-bin denominator, including some rows below the 0.70 high-confidence cutoff in the 0.50-0.75 bin. The artifact now includes `high_confidence_n`, count, high-confidence-denominator rate, and share-of-bin.
- Medium issue fixed: the `minimum_intersection_support` monitoring check displayed threshold `50` while the observed value was a count of violating intersections. It now uses threshold `0` violations and records the configured `n>=50` and `positive_outcomes>=20` rule in `details`.
- Medium issue fixed: documentation promised deterministic stratified bootstrap intervals, but the prior bootstrap resampled whole target/reference groups. The implementation now resamples binary predictions within outcome strata and preserves outcome-stratum counts.
- Implementation discovery: a direct DataFrame-based stratified bootstrap made artifact generation too slow. The final implementation keeps the stratified estimand but uses NumPy array resampling inside the interval loop.
- Protected/audit-only leakage review: model feature manifests exclude audit-only fields, v2 uses only job-relevant features, and a new regression test confirms changing only `gender_group`, `race_ethnicity_group`, `age_band`, and `intersection_group` does not change v1 or v2 model scores.
- Counterfactual review: pair integrity is validated before scoring, v1 fixture flip rate remains visibly above v2, and docs/app language treats fixtures as synthetic stress tests rather than causal estimates.
- Documentation review: README, dataset card, model card, audit report, monitoring plan, decision log, and limitations consistently state synthetic/non-hiring/non-legal boundaries and do not claim deployment.

## 9. Validation evidence

Commands run for this audit:

- `pwd && rg --files -g '!*__pycache__*' -g '!*.pyc'` -> listed repository files under the expected workspace.
- `git status --short --branch` -> `## codex/build-audit-lab...origin/codex/build-audit-lab`.
- `sed -n '1,240p' AGENTS.md` -> read successfully.
- `sed -n '1,260p' PROJECT_SPEC.md`, `sed -n '261,620p' PROJECT_SPEC.md`, and `sed -n '621,980p' PROJECT_SPEC.md` -> read full spec successfully.
- `sed -n '1,260p' .agent/PLANS.md` -> read successfully.
- `sed -n '1,360p' .agent/EXEC_PLAN_BUILD.md` -> read successfully.
- `python --version` -> failed on this host: `zsh:1: command not found: python`.
- `python3 --version` -> `Python 3.9.6`.
- `.venv/bin/python --version` -> `Python 3.12.13`.
- Baseline `.venv/bin/python scripts/generate_demo_data.py` -> passed; generated `2400` baseline applicants, `4800` decision rows, and `800` monitoring applicants.
- Baseline `.venv/bin/python scripts/build_artifacts.py` -> passed; built audit artifacts and generated documentation.
- Baseline `.venv/bin/python -m pytest -q` -> passed; `35 passed in 6.99s`.
- Baseline `.venv/bin/ruff check .` -> passed; `All checks passed!`.
- Baseline `.venv/bin/ruff format --check .` -> passed; `38 files already formatted`.
- Baseline `.venv/bin/python scripts/validate_artifacts.py` -> passed; `Artifact validation passed.`
- After initial stratified-bootstrap patch, `.venv/bin/python -m pytest -q` -> passed; `38 passed in 8.30s`.
- `.venv/bin/python scripts/build_artifacts.py` was interrupted twice while optimizing bootstrap performance. Both interrupted traces were inside DataFrame-based stratified bootstrap resampling, confirming the performance bottleneck.
- After NumPy bootstrap rewrite, `.venv/bin/python -m pytest -q` -> passed; `38 passed in 7.02s`.
- Final `.venv/bin/python scripts/generate_demo_data.py` -> passed; generated `2400` baseline applicants, `4800` decision rows, and `800` monitoring applicants.
- Final `.venv/bin/python scripts/build_artifacts.py` -> passed; built audit artifacts and generated documentation.
- Artifact inspection after fixes -> `assisted score/decision mismatches 0`; `human_review_time_seconds` present; monitoring support threshold is `0` violations with details `requires n>=50 and positive_outcomes>=20 for each intersection`.
- `.venv/bin/streamlit run app.py --server.headless true --server.port 8501` -> passed; server started at `http://localhost:8501`.
- Browser smoke at default viewport -> home page and all seven page routes rendered disclosures with no Streamlit exceptions or traceback text. Wide dataframes produce horizontal scroll containers, expected for large tables.
- Browser smoke at 390x844 viewport -> all seven page routes rendered disclosures with no Streamlit exceptions, no traceback text, and no obvious overflowing headings/body controls. Console showed only nonfatal Streamlit GraphViz worker warnings.
- Final `.venv/bin/python -m pytest -q` -> passed; `38 passed in 6.84s`.
- Final `.venv/bin/ruff check .` -> passed; `All checks passed!`.
- Final `.venv/bin/ruff format --check .` -> passed; `38 files already formatted`.
- Final `.venv/bin/python scripts/validate_artifacts.py` -> passed; `Artifact validation passed.`
- Final `.venv/bin/python scripts/smoke_test_app.py` -> passed; `Compiled 8 Streamlit modules.`
- Hygiene scan `rg -n "sk-[A-Za-z0-9]|api[_-]?key|secret|password|token|credential" ...` -> found only policy/documentation mentions of secrets, no secret values.
- Hygiene scan `rg -n "https?://|www\\." ...` -> found only the validator's blocked `http://example` string; README still states no live demo is deployed from this local build.
- Hygiene scan for email, phone, and SSN-like patterns in `data`, `artifacts`, `docs`, source, scripts, tests, app, and pages -> no matches.

## 10. Remaining risks and handoff

- Release recommendation: ready with stated limitations.
- Stated limitations: no external deployment or remote CI run was verified in this audit; local generic `python` command is unavailable on this host, so validation used the Python 3.12 project venv; full artifact rebuild is an offline multi-minute step; wide dataframes rely on horizontal scrolling; monitoring warnings remain intentionally visible in the simulated current batch.
- Remaining external step: push/authenticate/deploy through GitHub and Streamlit Community Cloud if a public live URL is desired. Do not claim deployment until verified.
