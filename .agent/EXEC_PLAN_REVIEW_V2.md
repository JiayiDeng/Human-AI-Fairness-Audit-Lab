# ExecPlan: Methodological Review and Release-Quality V2 Fixes

## 1. Goal and user-visible outcome

Deliver a release-quality v2 of Human-AI Fairness Audit Lab that preserves the existing seven-page Streamlit audit lab while fixing the methodological issues identified in the independent review request. A reviewer should be able to run the committed scripts, inspect the app, and see a clear synthetic-data audit demonstration with no API keys, no real applicant data, no external database, no paid services, and no claims of legal compliance or real-world discrimination.

Verification target:

- deterministic generation with canonical seed `20260703`;
- non-overlapping training, validation, held-out audit, and monitoring partitions;
- model v1/v2 fit only on training data, with validation used only for calibration/policy choices and headlines computed from the held-out audit partition;
- monitoring scored with the frozen training-fit models;
- separate direct-input invariance and end-to-end extraction sensitivity counterfactual suites;
- corrected model-score, human-decision, and AI-assisted policy-decision semantics;
- complete override denominator metrics;
- v2 feature governance excluding audit-only fields and problematic context fields;
- updated docs, generated artifacts, tests, CI, and Streamlit presentation.

## 2. Current repository state

Repository inspected on 2026-07-03.

- Current branch: `codex/audit-lab-methodology-v2`.
- Remote: `origin https://github.com/JiayiDeng/Human-AI-Fairness-Audit-Lab.git`.
- Baseline commit: `452d3bfff16dd5c86161fb8aedb5483eb420fd0e` (`Build synthetic human-AI fairness audit lab`).
- The branch was created from the previous build branch with uncommitted release-audit work preserved. Dirty files at plan creation included source modules, generated artifacts, docs, and tests; these changes are treated as potentially useful work and will be integrated rather than reverted.
- Existing app structure matches the project spec: `app.py` plus seven Streamlit pages, business logic in `src/hai_audit/`, scripts in `scripts/`, docs in `docs/`, tests in `tests/`, and generated artifacts in `artifacts/`.
- README currently says the live demo is not deployed from the local build.

Baseline artifacts from commit `452d3bf`:

- canonical audit sample size: 2,400 rows;
- model v1 AUC: `0.7301230215645604`;
- model v2 AUC: `0.7369319409788395`;
- v1 supported max-min TPR gap: `0.2716857610474631`;
- v2 supported max-min TPR gap: `0.1541846006695361`;
- direct counterfactual flip rates: v1 `0.096`, v2 `0.0`;
- `overall_metrics.csv` reports `roc_auc`, `log_loss`, and `brier_score` for human-only and AI-assisted workflow decisions, which overstates those decisions as calibrated probabilities;
- counterfactual artifacts have only one suite and do not distinguish direct model-input invariance from end-to-end extraction sensitivity;
- monitoring currently checks one counterfactual flip-rate path rather than separate direct and end-to-end suites.

Primary methodological gaps confirmed by inspection:

- current baseline generated and scored one 2,400-row canonical batch, so training/evaluation leakage is not yet structurally prevented;
- v2 scoring features include `career_gap_months` and `resume_completeness`, which the review request classifies as problematic for v2 scoring;
- generated criterion uses career gap directly in the baseline implementation;
- AI-assisted final decisions are paired with a score in ways that blur model probability, human probability, and policy-overridden decision semantics;
- override metrics need explicit all-case denominators and among-override shares;
- headline gap wording must use supported max-min gap semantics, not an arbitrary signed reference comparison;
- docs and app copy need updated methodological boundaries and the supplied Streamlit URL.

## 3. Scope

Required work:

- Create deterministic partitions: training at least 6,000, validation at least 2,000, audit exactly 2,400, monitoring at least 800 shifted.
- Fit model v1 and v2 only on training; use validation only for calibration/policy artifacts; score audit and monitoring with frozen trained models.
- Add tests that prove partition non-overlap and prevent fitting on audit or monitoring rows.
- Rename the existing direct counterfactual framing to "Direct-input invariance regression tests".
- Add "End-to-end extraction sensitivity tests" with identical latent job qualifications, alternative synthetic fixtures, deterministic extraction/preprocessing changes, pair-integrity checks, and separate reporting.
- Fix workflow score semantics by separating `assisted_pre_policy_score`, `assisted_policy_decision`, and `assisted_post_policy_score` or an equivalent defensible schema.
- Split model-only calibration/performance tables from workflow-decision tables; do not compute Brier/log-loss/ECE/AUC for human-only or policy-overridden assisted final decisions unless the displayed score is a real probability for that decision.
- Add full override denominator metrics and clear labels.
- Remove `career_gap_months` and `resume_completeness` from v2 scoring; ensure audit-only and proxy fields are excluded from v2; document age/experience construct caveats.
- Add uncertainty for supported max-min gap and v1-v2 change.
- Update monitoring to include separate direct and end-to-end counterfactual regression checks.
- Update all required docs plus `docs/METHODOLOGICAL_REVIEW_V2.md`.
- Reach at least 50 meaningful tests, with independent metric checks and counterfactual pair integrity checks.
- Run and record required validation commands, including local Streamlit smoke test and rendered app inspection.

Optional enhancements if time permits:

- Add a short app screenshot or lightweight GIF generated from the local app for README/docs, if tooling permits without external services.
- Add convenience Makefile targets while keeping direct commands authoritative.

Explicit non-goals:

- No real applicant, employee, client, HumRRO, AAMC, state-assessment, or confidential data.
- No public deployment claim unless a real URL is verified.
- No external API key, paid database, login, or model-provider dependency.
- No legal-compliance, causation, or protected-characteristic inference claims.

## 4. Architecture and data flow

Planned v2 data flow:

1. `scripts/generate_demo_data.py` calls `src/hai_audit/data_generation.py` to generate four deterministic partitions:
   - `training`: model fitting only;
   - `validation`: threshold/calibration/policy development only;
   - `audit`: exactly 2,400 held-out cases for headline and app metrics;
   - `monitoring`: shifted 800+ cases for regression/monitoring checks.
2. The generator writes raw synthetic CSVs under `data/raw_synthetic/`, retaining `data_partition` and globally unique `applicant_id` prefixes.
3. `src/hai_audit/model_simulation.py` trains a reusable model bundle only on `training` and scores validation, audit, monitoring, and counterfactual frames without refitting.
4. `src/hai_audit/reviewer_simulation.py` adds human-only and AI-assisted workflow decisions with explicit pre-policy model score, policy decision, and post-policy score semantics.
5. `scripts/build_artifacts.py` reads generated decisions and produces metrics, uncertainty, calibration, threshold curves, counterfactual suites, monitoring checks, reports, and synchronized docs.
6. Streamlit pages load committed/precomputed artifacts through `src/hai_audit/views.py` and remain thin display layers.
7. `scripts/validate_artifacts.py`, pytest, Ruff, and CI verify schema, reproducibility, documentation, and responsible-use boundaries.

Key files expected to change:

- `src/hai_audit/config.py`
- `src/hai_audit/data_generation.py`
- `src/hai_audit/model_simulation.py`
- `src/hai_audit/reviewer_simulation.py`
- `src/hai_audit/metrics.py`
- `src/hai_audit/uncertainty.py`
- `src/hai_audit/calibration.py`
- `src/hai_audit/counterfactuals.py`
- `src/hai_audit/human_ai.py`
- `src/hai_audit/monitoring.py`
- `src/hai_audit/reporting.py`
- `src/hai_audit/validation.py`
- `src/hai_audit/views.py`
- `scripts/generate_demo_data.py`
- `scripts/build_artifacts.py`
- tests, docs, README, CI/deployment config, generated data/artifacts.

## 5. Statistical design

Estimands and metrics:

- Model-only performance: selection rate, accuracy, precision, recall/TPR, FPR, FNR, specificity, NPV, ROC AUC, log loss, Brier score, and expected calibration error where a probabilistic model score is defined.
- Workflow performance: selection rate, accuracy, precision, recall/TPR, FPR/FNR, agreement, override, escalation, and automation-bias risk metrics for human-only, model-only, and AI-assisted decisions. Calibration metrics are omitted or `NA` for human-only and policy-overridden final decisions.
- Subgroup/intersectional fairness diagnostics: per-group sample size, selection rate, TPR/FPR/FNR, four-fifths diagnostic ratio, differences to reference where relevant, and supported max-min gaps with minimum-count warnings.
- Headline gap: supported max-min TPR gap across eligible intersectional groups, with uncertainty for v1, v2, and v1-v2 change.
- Counterfactual diagnostics:
  - Direct-input invariance regression tests: direct fixture changes into model-visible inputs; v2 zero flips are reported as a design regression property, not broad fairness proof.
  - End-to-end extraction sensitivity tests: identical latent qualifications, alternative synthetic document fixtures, deterministic extraction/preprocessing changes to observed evidence, separate integrity checks and reporting.
- Human override metrics: all-case override rates, all-case appropriate/harmful rates, shares among overrides, net corrections per 100 cases, high-confidence disagreement counts, and incorrect model acceptance among high-confidence disagreements.
- Monitoring: shifted synthetic monitoring batch, frozen models, direct and end-to-end counterfactual regression checks, model quality, gap changes, missingness/material-shift checks, and support warnings.

Uncertainty:

- Deterministic bootstrap with configured seed for key group gaps and model comparisons.
- Suppress or visibly warn for unstable group estimates below configured minimum counts.
- Validation artifacts record command outcomes and any unstable metrics.

Interpretation limits:

- All findings are synthetic and generated by transparent design mechanisms.
- Metrics are diagnostic screens; they do not establish legal compliance, discrimination, causation, or bias source attribution.
- Protected attributes are audit labels only; the system does not infer protected characteristics from names.

## 6. Milestones

### Milestone 1: Partitioned data and leakage-safe model training

- Modify `config.py`, `data_generation.py`, `model_simulation.py`, and `scripts/generate_demo_data.py`.
- Add partition sizes, unique prefixes, criterion-input governance, training-only model bundles, and validation/audit/monitoring scoring.
- Tests: partition sizes, non-overlap, model fitting restricted to training IDs, v2 feature exclusions, criterion governance.
- Expected result: generated data contains training/validation/audit/monitoring partitions; audit headlines use exactly 2,400 held-out rows.

### Milestone 2: Workflow score semantics and override denominators

- Modify `reviewer_simulation.py`, `metrics.py`, `human_ai.py`, `calibration.py`, artifacts, docs, and Streamlit tables.
- Add explicit assisted pre-policy score, policy decision, post-policy score semantics; split model probability metrics from workflow metrics.
- Add all requested override denominator metrics and labels.
- Tests: no calibration metrics for human/policy decisions, override denominator formulas, high-confidence disagreement calculations.
- Expected result: UI and docs no longer pair final policy decisions with unrelated probabilities.

### Milestone 3: Counterfactual suite split and extraction sensitivity

- Modify `counterfactuals.py`, `monitoring.py`, build artifacts, docs, and UI.
- Preserve direct regression tests under the honest name; add end-to-end extraction sensitivity with latent pair integrity and observed extraction-change checks.
- Tests: latent-pair equality, observed extraction differences, deterministic scoring, suite-specific monitoring checks.
- Expected result: app and artifacts report the two suites separately with correct interpretation.

### Milestone 4: Metrics, uncertainty, calibration grouping, monitoring, and mitigation comparison

- Modify `metrics.py`, `uncertainty.py`, `calibration.py`, `monitoring.py`, `reporting.py`, and views.
- Use supported max-min TPR gaps for headlines, add bootstrap CIs for v1/v2/change, add calibration grouping selector and unstable-bin warnings, update mitigation comparison and monitoring artifacts.
- Tests: independent fairness metric verification, uncertainty reproducibility, monitoring threshold statuses.
- Expected result: headline claims are supported by held-out audit metrics and documented uncertainty.

### Milestone 5: Documentation, release hardening, app inspection, and commit

- Update README, all required docs, `docs/METHODOLOGICAL_REVIEW_V2.md`, CI, requirements pins, validation script, and generated artifacts.
- Run required commands:
  - `python scripts/generate_demo_data.py`
  - `python scripts/build_artifacts.py`
  - `python -m pytest -q`
  - `ruff check .`
  - `ruff format --check .`
  - `python scripts/validate_artifacts.py`
  - `streamlit run app.py --server.headless true --server.port 8501`
- Inspect rendered pages for clipping, misleading labels, unstable metrics, unsupported claims, and inconsistent docs.
- Commit coherent milestones if repository permissions allow.
- Expected result: deploy-ready branch with no broken checks and no fabricated deployment claim.

## 7. Progress log

- [x] 2026-07-03: Read `AGENTS.md`, `PROJECT_SPEC.md`, `.agent/PLANS.md`, README, source tree, scripts, tests, docs, artifacts, CI state, and the attached review request.
- [x] 2026-07-03: Inspected repository status, current branch, remote configuration, file inventory, and baseline committed artifacts.
- [x] 2026-07-03: Created branch `codex/audit-lab-methodology-v2` from baseline commit `452d3bf`, preserving useful uncommitted release-audit work.
- [x] 2026-07-03: Created this v2 ExecPlan before implementation code.
- [x] 2026-07-03: Milestone 1 complete. Added training/validation/audit/monitoring partitions, training-only model bundles, v2 feature exclusions, criterion governance metadata, validation/audit/monitoring scoring, and leakage regression tests.
- [x] 2026-07-03: Milestone 2 complete. Added assisted pre-policy score, policy decision, post-policy score, probability-metric suppression for human/assisted policy decisions, and all requested override denominator metrics.
- [x] 2026-07-03: Milestone 3 complete. Split counterfactuals into Direct-input invariance regression tests and End-to-end extraction sensitivity tests with latent-pair and observed-extraction integrity checks.
- [x] 2026-07-03: Milestone 4 complete. Updated supported max-min TPR headline semantics, added bootstrap uncertainty for v1/v2/change, calibration grouping and unstable-bin warnings, and separate monitoring checks for direct/end-to-end counterfactual regressions.
- [x] 2026-07-03: Milestone 5 complete. Updated generated docs, README live URL, screenshot preview, dependency pins, validation script, tests, artifacts, and Streamlit UI; completed local rendered page inspection.

## 8. Decisions and discoveries

- Preserve the existing architecture and seven-page app. The review asks for release-quality v2 fixes, not a rewrite.
- Treat the uncommitted release-audit changes inherited from the previous branch as user/work-in-progress changes. Integrate useful pieces and avoid blind overwrite.
- Use partition-specific seeds and applicant ID prefixes to make leakage tests simple and robust.
- Keep `data/raw_synthetic/applicants.csv` as the audit partition alias for app compatibility while adding explicit partition-specific raw files.
- Remove `career_gap_months` and `resume_completeness` from v2 scoring. Keep them available as synthetic context/audit or uncertainty/escalation features where documented.
- Maintain v1 proxy sensitivity as a transparent synthetic failure mechanism; document that v2 direct zero flips are a regression-test property only.
- Use the requested Streamlit URL in README as the configured public demo location, but do not claim verified deployment unless actually verified.
- `python` is not installed on this host's PATH; final commands were run with `.venv/bin/python` from Python 3.12.13. The required bare `python ...` forms cannot execute here until the shell maps `python` to a suitable interpreter.
- Dependency versions are pinned in both `requirements.txt` and `pyproject.toml` to the locally validated environment.
- The app screenshot at `artifacts/figures/app_executive_summary.png` was captured from the running local Streamlit app and referenced in README.

## 9. Validation evidence

Commands already run:

- `git status --short --branch`
  - Outcome: on `codex/audit-lab-methodology-v2` with inherited dirty changes.
- `git remote -v`
  - Outcome: `origin` fetch/push points to `https://github.com/JiayiDeng/Human-AI-Fairness-Audit-Lab.git`.
- `git branch --show-current`
  - Outcome: `codex/audit-lab-methodology-v2`.
- Compact baseline artifact read from `git show HEAD:<artifact>`
  - Outcome: recorded baseline headline, overall, workflow, counterfactual, and monitoring findings above.

Final validation commands:

- `python --version`
  - Outcome: failed because `python` is not on PATH (`zsh:1: command not found: python`).
- `.venv/bin/python scripts/generate_demo_data.py`
  - Outcome: passed. Generated `6000` training applicants, `2000` validation applicants, `2400` held-out audit applicants, `4800` audit decision rows, and `800` monitoring applicants.
- `.venv/bin/python scripts/build_artifacts.py`
  - Outcome: passed. Built audit artifacts and generated documentation.
- `.venv/bin/python -m pytest -q`
  - Outcome: passed. `56 passed in 16.94s`.
- `.venv/bin/ruff check .`
  - Outcome: passed. `All checks passed!`.
- `.venv/bin/ruff format --check .`
  - Outcome: passed. `38 files already formatted`.
- `.venv/bin/python scripts/validate_artifacts.py`
  - Outcome: passed. `Artifact validation passed.`
- `.venv/bin/python scripts/smoke_test_app.py`
  - Outcome: passed. `Compiled 8 Streamlit modules.`
- `.venv/bin/streamlit run app.py --server.headless true --server.port 8501`
  - Outcome: passed. Server started at `http://localhost:8501`; it was stopped after inspection.
- Browser inspection of local Streamlit app
  - Outcome: passed. All seven routes rendered with no Streamlit exceptions, no traceback text, no console errors, and no detected mobile horizontal overflow at `390x844`; the only visible warning was the intended unstable calibration-bin warning.
- Screenshot capture
  - Outcome: passed. Saved `artifacts/figures/app_executive_summary.png`.
- Fresh-environment install check
  - Outcome: initial sandboxed pip install failed due DNS/network restriction. With user-approved network escalation, `/private/tmp/hai_audit_fresh_env/bin/python -m pip install -r requirements.txt` passed, fresh import smoke passed on Python `3.12.13`, and `/private/tmp/hai_audit_fresh_env/bin/python -m pytest -q` passed with `56 passed in 18.08s`.
- `git commit -m "Fix audit lab methodology v2"`
  - Outcome: passed. Created local commit `3c9d5ef` on branch `codex/audit-lab-methodology-v2`.
- `git push -u origin codex/audit-lab-methodology-v2`
  - Outcome: failed because HTTPS GitHub authentication is unavailable in this session: `could not read Username for 'https://github.com': Device not configured`.

## 10. Remaining risks and handoff

Risks:

- Larger partition sizes and bootstrap artifacts make `scripts/build_artifacts.py` an offline precompute step of roughly 1-2 minutes in this environment; Streamlit itself loads committed artifacts responsively.
- Dependency pins were validated in the local `.venv` and in a temporary fresh environment after network approval.
- The actual Streamlit Community Cloud deployment may require external authentication not available in this local session.
- The README includes the configured Streamlit URL supplied in the request, but this session did not verify external deployment.
- GitHub push and external deployment remain one-time authenticated actions for the user or an environment with GitHub/Streamlit credentials.

Deployment plan:

- Keep `app.py` as the Streamlit entry point.
- Keep generated artifacts committed so the app can load without recomputation.
- Require no secrets.
- If authenticated deployment access is unavailable, leave exact one-time Streamlit Community Cloud steps in README/final handoff and do not claim a verified live URL.
