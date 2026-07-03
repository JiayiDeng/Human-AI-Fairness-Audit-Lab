# Execution Plans

Use an ExecPlan for complex features, broad refactors, or end-to-end milestones. An ExecPlan is a living implementation document that lets a new agent continue with only the repository and the plan.

Create plans as `.agent/EXEC_PLAN_<topic>.md` and keep them updated throughout implementation.

Each ExecPlan must contain:

## 1. Goal and user-visible outcome
State what will exist when the plan is complete and how a reviewer can verify it.

## 2. Current repository state
List relevant files, existing behavior, known gaps, and constraints discovered by inspection.

## 3. Scope
Separate required work, optional enhancements, and explicit non-goals.

## 4. Architecture and data flow
Describe components, file paths, interfaces, schemas, and how data moves from generation through evaluation to the app.

## 5. Statistical design
Specify estimands, metrics, reference groups, uncertainty approach, suppression rules, and interpretation limits.

## 6. Milestones
Use ordered milestones that each leave the repository runnable. For every milestone include:
- files to create or modify;
- implementation details;
- tests and commands;
- expected observable result;
- rollback or fallback notes where relevant.

## 7. Progress log
Maintain checkbox items with timestamps or concise status notes. Update at every meaningful stopping point.

## 8. Decisions and discoveries
Record assumptions, changes from the original design, unexpected findings, and why choices were made.

## 9. Validation evidence
Record exact commands run and their outcomes. Do not state that checks passed unless they were actually run successfully.

## 10. Remaining risks and handoff
List unresolved items, external deployment steps, known limitations, and the next recommended action.

While implementing, proceed milestone by milestone without repeatedly asking for permission. Resolve reversible ambiguities using the project mission and document the decision. Ask only when blocked by credentials, an irreversible external action, or a material product choice that cannot be safely inferred.
