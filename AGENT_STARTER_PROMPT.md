# AI Agent Starter & Prompting Playbook

Copy the relevant prompt block below when starting a new session, assigning a focused coding task, debugging a failure, or committing changes in `Project_template`.

---

## 1. Session Start / Onboarding Prompt (Paste First)

```markdown
Before doing anything else, run the audit procedure in `agents/rules/CODEBASE_AUDIT.md`
and report your findings.

Then read, in this order:
1. `docs/DEFINE.md`
2. `docs/DESIGN.md`
3. Active phase spec: `docs/phases/<PHASE>.md` (start with MVP Milestone 1)
4. Active progress tracker: `docs/progress/<PHASE>_STATUS.md`

Also confirm you understand and will follow all rules under `agents/rules/`:
- `agents/rules/AGENT_AI.md` (No Vibe Coding / spec-first gate, MVP-first, work & debug loops)
- `agents/rules/NAMING_CONVENTION.md`
- `agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md`
- `agents/rules/MD_CONVENTION.md`
- `agents/rules/RESULTS_REPORTING.md` (5W1H for every metric)
- `agents/templates/SMOKE_TEST_CHECKLIST.md`

Pre-Code Spec Gate (Rule: No code before DEFINE + DESIGN are complete):
1. Check whether `docs/DEFINE.md` and `docs/DESIGN.md` are completed for this task.
   If anything is missing or ambiguous, stop and clarify before writing code.
2. Summarize your understanding of the project and current goal in ~150 words.
3. Propose a minimal, MVP-first step-by-step plan for `<CURRENT_PHASE_OR_TASK>` only,
   listing files to touch and exact verification commands.
4. List any assumptions or ambiguities I must confirm first.
5. Write minimal, modular, self-contained code with narrow interfaces when approved — no speculative abstractions, no unrequested features, and no cross-module tangling as the project grows.

Wait for my go-ahead before writing or modifying files.
```

---

## 2. Task Execution Prompt (`Good Prompt = Context + Small Scope + Eval Criteria`)

Follow the work loop: **`Describe → Generate → Review → Run → Test → Refactor → Commit`**.

```markdown
Context:
- Spec references: `docs/DEFINE.md` (§...), `docs/DESIGN.md` (§...)
- Target file(s): `<exact file path(s)>`
- Constraints: MVP-first, modular & self-contained code with narrow interfaces (prevent tangling), minimal diff, adhere to `agents/rules/`.

Task (Small Scope):
- Implement ONLY `<single module / function / endpoint / script>` doing `<exact behavior>`.

Evaluation Criteria:
- Run `<exact command, e.g., pytest tests/test_<name>.py -v>` and confirm all tests pass.
- Update `docs/AI-Human-logs/<YOUR_NAME>.md` notes if requested.
```

---

## 3. Debug Prompt (6 Intake Fields + 4-Step AI Debug Protocol)

```markdown
Debug this failure using:
1. Analyze the cause -> 2. Rank hypotheses -> 3. Method to identify/verify -> 4. Make minimal fix/changes.

- Expected behavior: <what should happen>
- Actual behavior: <what actually happens>
- Environment: <OS, Python/runtime version, GPU/CPU, key package versions>
- Relevant code: <file paths and line numbers>
- Recent changes: <latest commit, config change, or installed package>
- Error message / traceback:
```text
<paste exact command and full error output>
```

```

---

## 4. Commit Approval Prompt

```markdown
Verify tests/lint (`pytest tests/ -q`, `ruff check src tests`), summarize the verified diff,
generate a concise Conventional Commit message per `agents/rules/COMMIT_CONVENTION.md`,
and wait for my approval before finalizing the commit.
```
