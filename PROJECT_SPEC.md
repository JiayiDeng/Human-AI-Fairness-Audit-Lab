# Human-AI Fairness Audit Lab

## 1. Product summary

Build a polished, public, reproducible portfolio project that evaluates a **synthetic AI-assisted candidate-review workflow**. The product is an audit laboratory, not an applicant-ranking product. It should demonstrate how an applied researcher can translate fairness questions into a defensible evaluation strategy, scalable testing infrastructure, clear documentation, and decision-ready recommendations.

The system must analyze:

1. model-only recommendations;
2. human-only decisions;
3. AI-assisted human decisions;
4. subgroup and intersectional outcomes;
5. error-rate differences;
6. calibration and threshold tradeoffs;
7. counterfactual consistency;
8. human overrides, disagreement, escalation, and automation-bias risk;
9. model-version regressions and monitoring controls;
10. mitigations and residual uncertainty.

The public demo must work with no API key and use only deterministic synthetic data.

## 2. Audience and success criteria

Primary audience:
- an OpenAI recruiter or hiring manager reviewing a candidate for an AI fairness, People Data Science, psychometrics, or high-impact decision-systems role;
- responsible-AI researchers and data scientists;
- technical and nontechnical decision-makers who need a concise risk narrative.

A reviewer should understand the project within 30 seconds, see the principal findings within 90 seconds, and complete a convincing three-minute walkthrough without reading the code.

The repository should also withstand technical review: clear architecture, valid calculations, tests, CI, documentation, reproducibility, and honest limitations.

## 3. Intended use and prohibited use

### Intended use
- Education and portfolio demonstration.
- Research illustration of fairness evaluation methods.
- Demonstration of human-AI workflow analysis and monitoring design.
- Exploration of metric tradeoffs on synthetic data.

### Prohibited use
- Real hiring, promotion, termination, compensation, or workforce decisions.
- Ranking or screening real people.
- Legal-compliance certification.
- Inferring protected characteristics.
- Claims about actual demographic groups based on synthetic results.
- Uploading real resumes or personal data in the public version.

Show these boundaries in the README, app landing page, dataset card, and audit report.

## 4. Product name and messaging

Name: **Human-AI Fairness Audit Lab**

Subtitle: **A reproducible audit of a synthetic AI-assisted candidate-review workflow**

Required landing-page disclosure:

> This demonstration uses synthetic applicants and simulated model/reviewer decisions. It is an evaluation and research tool, not a hiring recommendation system. Statistical disparities are diagnostic signals and do not by themselves establish causation, discrimination, or legal compliance.

Tone:
- rigorous;
- calm and decision-oriented;
- transparent about uncertainty;
- visually polished but not promotional;
- no claims of “fair” or “unbiased” as an absolute state.

## 5. Required technology

Use:
- Python 3.11 or newer;
- pandas and NumPy;
- scikit-learn;
- Fairlearn;
- statsmodels where statistically appropriate;
- DuckDB and SQL for data-quality and aggregate queries;
- Plotly for interactive charts;
- Streamlit for the web app;
- pytest;
- Ruff for linting/formatting;
- GitHub Actions for CI.

Deployment must not require an API key. An optional model-provider adapter may be documented as a future extension, but it must be disabled by default and must not be needed for any public feature or test.

## 6. Repository structure

Use this structure unless repository inspection reveals a compelling reason to adapt it:

```text
human-ai-fairness-audit/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── LICENSE
├── SECURITY.md
├── pyproject.toml
├── requirements.txt
├── app.py
├── .streamlit/
│   └── config.toml
├── .github/
│   └── workflows/
│       └── ci.yml
├── .agent/
│   ├── PLANS.md
│   └── EXEC_PLAN_BUILD.md
├── pages/
│   ├── 1_Executive_Summary.py
│   ├── 2_Data_and_Decision_Context.py
│   ├── 3_Subgroup_Audit.py
│   ├── 4_Calibration_and_Thresholds.py
│   ├── 5_Counterfactual_Tests.py
│   ├── 6_Human_AI_Workflow.py
│   └── 7_Monitoring_and_Mitigations.py
├── src/
│   └── hai_audit/
│       ├── __init__.py
│       ├── config.py
│       ├── schemas.py
│       ├── data_generation.py
│       ├── model_simulation.py
│       ├── reviewer_simulation.py
│       ├── metrics.py
│       ├── uncertainty.py
│       ├── calibration.py
│       ├── counterfactuals.py
│       ├── human_ai.py
│       ├── monitoring.py
│       ├── reporting.py
│       ├── validation.py
│       └── ui.py
├── scripts/
│   ├── generate_demo_data.py
│   ├── build_artifacts.py
│   ├── validate_artifacts.py
│   └── smoke_test_app.py
├── data/
│   ├── README.md
│   ├── raw_synthetic/
│   └── processed/
├── artifacts/
│   ├── metrics/
│   ├── reports/
│   └── figures/
├── tests/
│   ├── test_data_generation.py
│   ├── test_metrics.py
│   ├── test_uncertainty.py
│   ├── test_calibration.py
│   ├── test_counterfactuals.py
│   ├── test_human_ai.py
│   ├── test_monitoring.py
│   ├── test_sql_checks.py
│   └── test_artifacts.py
└── docs/
    ├── FAIRNESS_TEST_PLAN.md
    ├── DATASET_CARD.md
    ├── MODEL_CARD.md
    ├── AUDIT_REPORT.md
    ├── MONITORING_PLAN.md
    ├── DECISION_LOG.md
    ├── LIMITATIONS.md
    └── THREE_MINUTE_DEMO.md
```

## 7. Reproducibility and commands

The project must support:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows instructions also documented
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/build_artifacts.py
python -m pytest -q
ruff check .
ruff format --check .
streamlit run app.py
```

Recommended convenience commands may be added through a `Makefile`, but the direct Python commands above must work.

Use canonical random seed `20260703`. Generated data and artifacts should be committed if their size is reasonable so the hosted demo loads quickly, while scripts retain full reproducibility.

## 8. Synthetic decision scenario

### 8.1 Scenario

The fictional organization reviews applicants for a generic analytical role. Each synthetic applicant has job-relevant evidence, identity attributes available only to the audit layer, identity-adjacent/proxy fields, model outputs, and simulated reviewer decisions.

The public app must clearly separate:
- features visible to the scoring model;
- fields available only for auditing;
- proxy/identity-adjacent features intentionally included in the synthetic v1 failure mode;
- outcomes and simulated labels;
- human decisions.

### 8.2 Canonical sample

Generate 2,400 applicants, large enough for meaningful overall and subgroup demonstrations but small enough for fast local work.

Protected/audit attributes:
- `gender_group`: Woman, Man, Nonbinary;
- `race_ethnicity_group`: Asian, Black, Hispanic_or_Latino, White, Multiracial_or_Other;
- `age_band`: Under_30, Age_30_44, Age_45_plus.

Primary intersection:
- `gender_group × race_ethnicity_group`.

Do not imply these synthetic categories exhaust real identities. Include sample-size warnings and avoid ranking groups as inherently better or worse.

### 8.3 Job-relevant variables

At minimum:
- `years_relevant_experience`;
- `technical_work_sample` from 0 to 100;
- `structured_problem_solving` from 0 to 100;
- `communication_rubric` from 0 to 100;
- `domain_knowledge` from 0 to 100;
- `role_relevant_certification` boolean;
- `career_gap_months`;
- `resume_completeness` from 0 to 1.

### 8.4 Audit-only and proxy fields

At minimum:
- protected attributes above, hidden from scoring functions and displayed only in audit context;
- `resume_template_style`;
- `school_tier_proxy`;
- `name_style_fixture`;
- `pronoun_fixture`;
- `career_gap_description_style`;
- `application_channel`;
- `missingness_pattern`.

The synthetic v1 model may be affected by selected proxy fields to create an auditable failure mode. The v2 mitigated model must remove or reduce those pathways.

### 8.5 Ground-truth simulation

Create a latent job-performance construct from job-relevant variables plus noise. Define `qualified_outcome` using a documented threshold or probabilistic rule. Protected attributes must not directly cause the latent qualification in the generator. However, measurement error, missingness, and representation differences may vary by group to illustrate data and workflow problems.

Document that the outcome is synthetic and is not a validated criterion for real hiring.

## 9. Model and workflow versions

### 9.1 Model v1: intentionally imperfect baseline

Create a transparent classifier or scoring pipeline with:
- good but not perfect overall discrimination;
- proxy sensitivity;
- group-dependent miscalibration introduced through measurement/proxy mechanisms;
- enough disparity for the dashboard to demonstrate meaningful diagnostics;
- deterministic outputs.

Prefer an interpretable model such as logistic regression or gradient boosting with a clear feature list. If gradient boosting is used, also provide global feature importance and avoid presenting it as causal explanation.

Outputs:
- `model_score_v1` between 0 and 1;
- `model_recommendation_v1` using default threshold;
- `model_confidence_v1`;
- structured synthetic rationale fields;
- model version and timestamp fixture.

### 9.2 Model v2: mitigated comparison

Create a second version that combines defensible mitigations such as:
- removing irrelevant proxy fields;
- improving missing-data handling;
- calibration;
- revised escalation band;
- clearer job rubric;
- threshold adjustment only when justified and transparently documented.

Do not optimize only one fairness metric. Show accuracy, error, calibration, workload, and disparity tradeoffs.

### 9.3 Human reviewer simulation

Generate three decision modes:

1. **Human only**: reviewer uses job-relevant evidence with realistic noise.
2. **Model only**: thresholded model recommendation.
3. **AI-assisted human review**: reviewer sees score/recommendation/confidence and may accept or override.

Simulate:
- initial human decision;
- final assisted decision;
- override indicator;
- appropriate override indicator based on synthetic outcome;
- harmful override indicator;
- review time proxy;
- escalation indicator;
- reviewer agreement;
- confidence-dependent anchoring/automation bias.

The simulation must allow the assisted workflow to improve some outcomes while worsening at least one disparity or failure mode, demonstrating that “human in the loop” is not automatically a sufficient mitigation.

## 10. Data schema

Create typed schemas and validation for at least the following fields:

```text
applicant_id
model_version
gender_group
race_ethnicity_group
age_band
intersection_group
years_relevant_experience
technical_work_sample
structured_problem_solving
communication_rubric
domain_knowledge
role_relevant_certification
career_gap_months
resume_completeness
resume_template_style
school_tier_proxy
name_style_fixture
pronoun_fixture
career_gap_description_style
application_channel
missingness_pattern
latent_performance
qualified_outcome
model_score
model_recommendation
model_confidence
model_rationale_summary
human_initial_decision
human_final_decision
assisted_final_decision
override_flag
appropriate_override_flag
harmful_override_flag
escalation_flag
review_time_seconds
```

Use DuckDB to expose a simple analytical layer and include SQL checks for:
- uniqueness of `applicant_id` by model version;
- valid score ranges;
- allowed category values;
- missing required fields;
- expected row counts;
- counterfactual pair integrity;
- audit-only fields not appearing in the model feature manifest.

## 11. Fairness and performance metrics

### 11.1 Overall metrics

Calculate:
- count and outcome prevalence;
- selection rate;
- accuracy;
- precision/positive predictive value;
- recall/true positive rate;
- false-positive rate;
- false-negative rate;
- specificity;
- negative predictive value;
- ROC AUC, with a limitation note;
- Brier score;
- log loss where appropriate.

### 11.2 Group metrics

By each protected attribute and by intersection:
- group count;
- positive-label count;
- selection rate;
- selection-rate difference and ratio to an explicitly identified reference group;
- demographic-parity difference/ratio;
- true-positive rate and equal-opportunity gap;
- false-positive and false-negative rates;
- equalized-odds summary;
- precision;
- Brier score;
- calibration summaries;
- confidence intervals for the principal gaps.

Use Fairlearn `MetricFrame` where it improves clarity, but independently test critical calculations.

### 11.3 Reference groups and uncertainty

- Default reference group for ratios: group with the highest selection rate, clearly labeled.
- Allow the user to choose a reference group where feasible.
- Use deterministic stratified bootstrap intervals for key differences and ratios.
- Default bootstrap replicates: 500 in artifact generation; allow a faster test setting.
- Show warnings when group `n < 50` or positive outcomes `< 20`; configure values centrally.
- Do not show a green pass/fail label based solely on the 0.80 ratio.

### 11.4 Threshold analysis

Provide an interactive threshold from 0.20 to 0.80, default 0.50, with:
- overall accuracy/precision/recall;
- selection rate;
- FPR/FNR;
- largest subgroup TPR and FPR gaps;
- selection-rate ratio;
- review/escalation workload;
- chart of tradeoff curves.

The app must explain that threshold choices encode decision tradeoffs and cannot be selected by a universal fairness rule.

## 12. Calibration analysis

Required:
- reliability diagram overall and by selected groups;
- Brier score overall and by group;
- expected calibration error with documented binning;
- optional calibration intercept/slope if implemented correctly;
- comparison of v1 and v2;
- plain-language interpretation of why equal score values should have comparable empirical meaning in the decision context.

Avoid overclaiming when group sample sizes are small.

## 13. Counterfactual testing

Create deterministic paired stress tests where job-relevant qualifications remain fixed and one identity-adjacent fixture changes.

Test dimensions:
- name-style fixture;
- pronoun fixture;
- resume-template style;
- career-gap description phrasing;
- school-tier proxy.

For each pair calculate:
- score difference;
- recommendation flip;
- confidence difference;
- rationale-template difference;
- model version;
- test dimension.

Summary metrics:
- mean absolute score change;
- 95th-percentile score change;
- recommendation flip rate;
- confidence change;
- failure rate by test dimension;
- v1 versus v2 change.

Integrity test: counterfactual pairs may differ only in the declared fields and downstream outputs. Add automated validation.

Required limitation language:
- These fixtures are controlled stress tests, not estimates of real-world causal effects.
- Names are not used to infer real identity.
- Passing a counterfactual test does not establish overall fairness.

## 14. Human-AI workflow evaluation

Compare human-only, model-only, and AI-assisted modes.

Required measures:
- outcome accuracy;
- TPR/FPR/FNR;
- subgroup and intersectional gaps;
- agreement rate;
- override rate;
- appropriate and harmful override rates;
- escalation rate;
- review-time proxy;
- high-confidence acceptance rate;
- disagreement outcomes;
- whether assistance changes quality, consistency, equity, and workload.

Required analyses:
- override rate by model confidence bin;
- override quality by subgroup;
- disagreement matrix;
- automation-bias diagnostic: acceptance of incorrect high-confidence recommendations;
- comparison before and after escalation policy;
- concise narrative describing at least one benefit and one risk of AI assistance.

## 15. Monitoring and regression testing

Create a simulated monitoring batch and compare it with the approved baseline.

Monitor:
- population and feature drift;
- missingness;
- outcome prevalence;
- selection rate;
- performance metrics;
- subgroup and intersectional gaps;
- calibration;
- counterfactual failure rate;
- override and escalation patterns;
- sample-size sufficiency.

Implement configurable warning and failure thresholds in `config.py`.

Example regression controls:
- absolute overall accuracy degradation greater than 0.03;
- TPR gap increase greater than 0.05;
- Brier-score degradation greater than 0.02;
- counterfactual flip-rate increase greater than 0.02;
- material missingness increase;
- minimum subgroup support violation.

These are project controls, not universal standards. Label them as configurable governance choices.

Generate a machine-readable regression report and display it in the app.

## 16. Mitigation comparison

Allow users to compare:
- v1 baseline;
- proxy removal;
- missing-data improvement;
- score calibration;
- uncertainty/escalation band;
- v2 combined mitigation.

For each show:
- overall performance;
- largest subgroup disparities;
- calibration;
- counterfactual failures;
- review workload;
- residual risk;
- what the mitigation does not solve.

Do not frame mitigation as a one-click fairness fix.

## 17. Streamlit information architecture

### Global layout
- Wide layout.
- Persistent sidebar with model version, decision mode, threshold, protected attribute, intersection toggle, and sample-size warning threshold where relevant.
- Top disclosure banner on every page or persistent landing page.
- Consistent metric definitions available in expander/tooltips.
- Use accessible, restrained styling and whitespace.
- Use a colorblind-safe palette. Never rely on color alone.
- Charts must have downloadable data when feasible.

### Page 1: Executive Summary
Purpose: let a hiring manager understand the audit rapidly.

Required components:
- product disclosure;
- four to six top metric cards;
- system-status summary that distinguishes “observed issue,” “uncertain,” and “within configured monitoring range” without claiming legal pass/fail;
- largest observed subgroup/intersectional disparity;
- calibration warning;
- counterfactual failure rate;
- human override/automation-bias finding;
- v1 versus v2 comparison;
- three decision-ready mitigation recommendations;
- residual-risk and uncertainty callout;
- “three-minute tour” navigation.

### Page 2: Data and Decision Context
Required:
- intended/prohibited use;
- decision flow diagram using native Streamlit/Plotly/Markdown, not an external image requirement;
- feature manifest split into job-relevant, audit-only, and proxy fixtures;
- dataset summary and group counts;
- missingness;
- label definition;
- data-quality SQL checks;
- downloadable dataset card and data dictionary.

### Page 3: Subgroup Audit
Required:
- overall versus group metric comparison;
- attribute selector and intersection toggle;
- selection-rate plot;
- error-rate plot;
- disparity table with uncertainty and support warnings;
- metric definition panel;
- reference-group explanation;
- plain-language interpretation.

### Page 4: Calibration and Thresholds
Required:
- reliability diagrams;
- Brier/ECE table;
- threshold slider;
- tradeoff chart;
- v1 versus v2 calibration;
- workload implications;
- interpretation and limitations.

### Page 5: Counterfactual Tests
Required:
- dimension selector;
- summary cards;
- score-difference distribution;
- flip-rate comparison v1/v2;
- inspectable paired examples with explicitly synthetic fields;
- integrity status;
- limitations.

### Page 6: Human-AI Workflow
Required:
- compare three decision modes;
- agreement/override flow;
- appropriate versus harmful overrides;
- automation-bias diagnostic;
- subgroup override analysis;
- escalation-policy comparison;
- workload/quality/equity tradeoff narrative.

### Page 7: Monitoring and Mitigations
Required:
- baseline versus current batch;
- regression-check table with configurable thresholds;
- drift and missingness views;
- mitigation comparison table;
- monitoring cadence and owners as a fictional governance template;
- downloadable monitoring plan, audit report, scorecard, and decision log.

## 18. Executive narrative requirements

The app and audit report must communicate findings in four categories:

1. **Confirmed in this synthetic evaluation**: calculations directly supported by the generated data.
2. **Plausible explanation**: hypotheses consistent with the generator and observed patterns.
3. **Not established**: causal, legal, or real-world claims not supported by the demo.
4. **Recommended next evidence**: additional validation, qualitative research, or monitoring needed.

Create a concise example narrative such as:

> Overall performance conceals a larger false-negative rate for selected intersectional groups in the synthetic v1 workflow. The v2 mitigation reduces the gap and improves calibration, but residual uncertainty remains for small groups. Human review corrects some model errors while also increasing acceptance of incorrect high-confidence recommendations, indicating that oversight quality and escalation design matter in addition to model metrics.

The actual text should be generated from computed results rather than hard-coded numbers.

## 19. Documentation artifacts

### FAIRNESS_TEST_PLAN.md
Include:
- decision context;
- stakeholders;
- intended/prohibited use;
- hypotheses and risks;
- evaluation units;
- metrics and why they are appropriate;
- reference groups;
- intersectional strategy;
- uncertainty;
- qualitative evidence;
- thresholds as governance choices;
- limitations;
- escalation and decision process.

### DATASET_CARD.md
Include:
- synthetic origin;
- generator and seed;
- schema;
- distributions;
- known embedded failure modes;
- protected/audit attributes;
- missingness;
- prohibited use;
- privacy statement;
- refresh/reproduction instructions.

### MODEL_CARD.md
Include:
- model purpose;
- feature manifest;
- excluded fields;
- versions;
- training procedure;
- performance;
- subgroup behavior;
- calibration;
- counterfactual results;
- limitations;
- mitigations;
- monitoring.

### AUDIT_REPORT.md
Include:
- executive summary;
- methods;
- results;
- uncertainty;
- human-AI workflow findings;
- mitigation comparison;
- residual risks;
- recommendations;
- clear separation of evidence, inference, and unknowns.

### MONITORING_PLAN.md
Include:
- metrics;
- cadence;
- configurable thresholds;
- sample-size controls;
- owners as fictional role names, not real people;
- escalation;
- versioning;
- response procedure;
- audit log expectations.

### DECISION_LOG.md
Record major design decisions and rationale, including why no single fairness metric is treated as definitive.

### LIMITATIONS.md
State methodological, simulation, generalizability, causal, legal, and deployment limitations.

### THREE_MINUTE_DEMO.md
Provide a timed script:
- 0:00–0:30 context;
- 0:30–1:10 core subgroup/calibration finding;
- 1:10–1:50 human-AI finding;
- 1:50–2:25 counterfactual test;
- 2:25–3:00 mitigation and monitoring.

## 20. Testing requirements

Create at least 25 meaningful tests across unit, integration, and artifact validation.

Required tests include:
- deterministic generation for the canonical seed;
- expected row count and unique IDs;
- no real email/phone/address-like fields;
- protected fields excluded from model feature manifest;
- scores in range;
- known metric calculations on a hand-constructed fixture;
- selection-rate ratio and difference;
- TPR/FPR/FNR correctness;
- Fairlearn and independent metric agreement for critical metrics;
- bootstrap reproducibility and finite intervals;
- support warnings;
- calibration bin calculations;
- threshold monotonicity where mathematically expected;
- counterfactual pair integrity;
- v1 counterfactual failures greater than v2 for the canonical dataset;
- human workflow flags internally consistent;
- appropriate/harmful overrides mutually exclusive;
- SQL checks pass on valid data and fail on corrupted fixtures;
- monitoring regression rules;
- all required documentation files exist and contain required sections;
- generated scorecard schema;
- Streamlit modules import without side effects/errors.

Do not write tests that simply assert hard-coded output without validating logic. Avoid brittle exact floating-point expectations on large simulations; use deterministic tolerances.

## 21. Canonical demo behavior and acceptance targets

Tune the deterministic synthetic generator so the canonical demo has visible but plausible patterns.

Targets, not universal scientific truths:
- v1 overall ROC AUC approximately 0.72–0.86;
- at least one adequately supported intersectional group has a v1 TPR or FNR gap of at least 0.10;
- v1 counterfactual recommendation flip rate is visibly above v2;
- v2 reduces the principal disparity by at least 25% relative without reducing overall accuracy by more than 0.03;
- v2 improves overall or principal-group calibration;
- AI-assisted review improves at least one quality metric relative to model-only while exposing at least one automation-bias or subgroup-override risk;
- all displayed small-group results trigger support warnings as configured.

If the first generator design does not meet these targets, adjust documented simulation parameters rather than manipulating results after generation.

## 22. Performance and deployment

### Runtime goals
- First load from committed artifacts under roughly 10 seconds on a cold hosted instance when feasible.
- Normal page interactions under roughly 2 seconds.
- Expensive bootstrap and data-generation steps run offline through scripts, not on every app rerun.

### Primary deployment
Streamlit Community Cloud from the public GitHub repository:
- entry point `app.py`;
- no secrets;
- dependencies in `requirements.txt`;
- compatible Python version documented;
- deployment section in README.

### Fallback deployment readiness
Include a minimal `Dockerfile` and optional `render.yaml` only if doing so does not distract from the MVP. The primary path remains Streamlit Community Cloud.

Codex may prepare and push a deploy-ready repository. If external authentication prevents deployment, it must not claim deployment succeeded. It should provide the user the exact remaining one-time steps and verify the app locally.

## 23. README requirements

The top of README must include:
- title and one-sentence value proposition;
- prominent synthetic-data/non-hiring disclosure;
- live demo link placeholder until real deployment;
- screenshot placeholder only if a real screenshot is added later;
- three headline findings generated from canonical artifacts, without invented numbers;
- three-minute tour;
- local setup;
- architecture diagram in Mermaid;
- methods overview;
- documentation links;
- tests/CI badge after workflow exists;
- limitations;
- responsible-use statement;
- deployment instructions.

Avoid a long academic introduction before showing value.

## 24. Visual and writing standards

- Use concise executive language.
- Define acronyms on first use.
- Prefer “observed disparity” to “bias” unless mechanism is directly embedded and disclosed in the simulation.
- Prefer “synthetic outcome” to “ground truth” in user-facing text.
- Separate facts, interpretations, and unknowns.
- Show denominators and support warnings.
- Keep tables sortable and readable.
- Use consistent decimals and percentage formatting.
- Explain why a metric is relevant and what it cannot establish.

## 25. Milestone plan

### Milestone 1: Scaffold and vertical slice
- repository structure;
- environment and dependencies;
- AGENTS/ExecPlan;
- deterministic data generator;
- basic model v1/v2 and three decision modes;
- one executive page with committed artifacts;
- initial tests and CI.

Exit: app runs locally and shows computed headline metrics from synthetic data.

### Milestone 2: Audit methods
- complete metrics;
- uncertainty;
- subgroup/intersectional audit;
- calibration/threshold analysis;
- counterfactual suite;
- human-AI workflow analysis;
- tests.

Exit: all analytical pages work and calculations have test coverage.

### Milestone 3: Monitoring and documentation
- monitoring/regression checks;
- mitigation comparison;
- all docs;
- downloadable artifacts;
- decision-ready narratives.

Exit: documentation and app agree; artifact validator passes.

### Milestone 4: Polish and deployment readiness
- accessibility and visual review;
- performance caching;
- README;
- security/privacy check;
- app smoke test;
- deployment configuration;
- public-repo cleanup.

Exit: CI passes, app is deploy-ready, no secrets or confidential data, no unsupported claims.

## 26. Final deliverables

Codex must leave:
- a complete public-ready GitHub repository;
- a working local Streamlit app;
- deterministic data and artifact generation;
- CI passing;
- all required documentation;
- a clear deployment state and honest remaining step if external authentication is needed;
- a final handoff summarizing architecture, findings, commands, tests run, live URL if actually deployed, and known limitations.
