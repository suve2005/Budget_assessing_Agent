# Orchestration Patterns

Reference catalog of agent orchestration patterns this workspace endorses, plus anti-patterns to avoid. Read this before adding a new workflow or skill that coordinates multiple personas, or before introducing a new persona that "wraps" existing ones.

The governing rule: **the user (or a top-level coordinator/skill) is the orchestrator. Specialist personas do not invoke other specialist personas.** Skills are mandatory hops inside a persona's workflow.

---

## Endorsed patterns

### 1. Direct invocation (no orchestration)

Single persona, single perspective, single artifact. The default and the cheapest option.

```
user → specialist agent → report → user
```

**Use when:** the work is one perspective on one artifact and you can describe it in one sentence.

**Examples:**
- "Review this PR" → `code-review` skill or review agent
- "Find security issues in `auth.ts`" → `security-reviewer`
- "What tests are missing for the checkout flow?" → `test-engineer`

**Cost:** one round trip. The baseline you should always compare orchestrated patterns against.

---

### 2. Single-persona skill / slash command

A user-invoked skill that wraps one persona with the project's workflows. Saves the user from re-explaining the workflow every time.

```
/security-reviewer → security-reviewer agent (with security-and-hardening skill) → report
```

**Use when:** the same single-persona invocation happens repeatedly with the same setup.

**Cost:** same as direct invocation. The skill is just a saved prompt.

**Anti-signal:** if the skill's body is mostly "decide which persona to call," delete it and let the user call the persona directly.

---

### 3. Parallel fan-out with merge

Multiple personas operate on the same input concurrently, each producing an independent report. A merge step (in the main agent's context) synthesizes them into a single decision.

```
                    ┌─→ test-engineer     ─┐
fan out          ───┼─→ security-reviewer ─┤→ merge → go/no-go + rollback
                    └─→ debugger          ─┘
```

**Use when:**
- The sub-tasks are genuinely independent (no shared mutable state, no ordering dependency)
- Each subagent benefits from its own context window
- The merge step is small enough to stay in the main context
- Wall-clock latency matters

**Cost:** N parallel subagent contexts + one merge turn. Higher than direct invocation, but faster wall-clock and produces better reports because each subagent stays focused on its single perspective.

**Validation checklist before adopting this pattern:**
- [ ] Can I run all subagents at the same time without ordering issues?
- [ ] Does each persona produce a different *kind* of finding, not just the same finding from a different angle?
- [ ] Will the merge step fit in the main agent's remaining context?
- [ ] Is the user's wait time long enough that parallelism is actually noticeable?

If any answer is "no," fall back to direct invocation or a single-persona skill.

---

### 4. Sequential pipeline as user-driven steps

The user invokes skills or agents in a defined order, carrying context (or commit history) between them. There is no autonomous lifecycle orchestrator — the user IS the orchestrator.

```
user runs:  to-spec  →  to-tickets  →  implement  →  test-engineer  →  code-review  →  shipping-and-launch
```

**Use when:** the workflow has dependencies (each step needs the previous step's output) and human judgment between steps adds value.

**Cost:** one subagent context per step. Free for the orchestration layer because there is no extra orchestrator agent.

**Why not automate it:** an LLM "lifecycle orchestrator" would (a) lose nuance between steps because it has to summarize for hand-off, (b) skip the human checkpoints that catch wrong-direction work early, and (c) double the token cost via paraphrasing turns.

---

### 5. Research isolation (context preservation)

When a task requires reading large amounts of material that shouldn't pollute the main context, spawn a research subagent that returns only a digest.

```
main agent → research subagent (reads 50 files) → digest → main agent continues
```

**Use when:**
- The main session needs to stay focused on a downstream task
- The investigation result is much smaller than the input it consumes
- The decision quality benefits from the main agent having room to think after

**Examples:** "Find every call site of this deprecated API across the monorepo," "Summarize what these 30 ADRs say about caching."

**Cost:** one isolated subagent context. Worth it any time the alternative is loading hundreds of files into the main context.

**On Antigravity, use the built-in `research` subagent** (via `invoke_subagent` with `TypeName: "research"`) for read-only codebase exploration, or `.agents/agents/researcher/agent.md` when you need web-backed primary-source research and academic citations.

---

## Antigravity compatibility

This catalog is harness-agnostic. Here is how each pattern maps onto Antigravity CLI (`agy`) primitives.

### Where personas and skills live

Workspace custom agents live in `.agents/agents/<name>/agent.md`, and workspace skills live in `.agents/skills/<name>/SKILL.md`. Both are auto-discovered by Antigravity from the repository root.

### Subagents vs. Workflows vs. Swarms

Antigravity provides three multi-agent primitives:

| | Subagents (`invoke_subagent`) | Workflows (`run_workflow`) | Swarms (`/swarm`) |
|--|-------------------------------|----------------------------|-------------------|
| Coordination | Main agent fans out, subagents report back via `send_message` | Python script orchestrates fan-out, pipelines, and aggregation | Peer workers collaborate on a shared message board |
| Context | Isolated conversation per subagent | Isolated conversation per worker | Isolated conversation per worker |
| When to use | Single delegated tasks or small parallel fan-outs | Large structured fan-outs or staged pipelines | Multi-perspective collaborative work needing peer debate |
| Workspace | `inherit`, `share`, or `branch` | Configurable per worker | `inherit`, `share`, or `branch` |

### Built-in subagents to know about

Before defining a new custom subagent, check whether a built-in or workspace agent covers the role:

| Agent | Purpose |
|-------|---------|
| `research` (built-in) | Read-only codebase search and analysis (Pattern 5: research isolation). |
| `self` (built-in) | Inherits full parent capabilities in an isolated conversation. |
| `.agents/agents/*` (workspace) | Specialist personas (`architect`, `coder`, `debugger`, `orchestrator`, `researcher`, `security-reviewer`, `software-engineer`, `test-engineer`). |

### Spawning multiple subagents in parallel

In Antigravity, parallel fan-out (Pattern 3) works by issuing **multiple `invoke_subagent` calls in a single assistant turn** (each runs asynchronously in the background and notifies you on completion), or by using `run_workflow` for large scripted fan-outs. Sequential turns serialize execution.

### Guardrails for specialist personas

- Keep specialist personas focused on their own single perspective; only the `orchestrator` agent (or the main session) should invoke other specialist subagents.
- Never allow uncontrolled recursive subagent trees.

---

## Anti-patterns

### A. Router persona ("meta-orchestrator")

A persona whose only job is to decide which other persona to call.

```
/work → router-persona → "this needs a review" → reviewer → router (paraphrases) → user
```

**Why it fails:**
- Pure routing layer with no domain value
- Adds two paraphrasing hops → information loss + roughly 2× token cost
- The user already knew they wanted a review; they could have invoked the specialist directly
- Replicates the work that skills and intent mapping in `AGENTS.md` / `GEMINI.md` already do

**What to do instead:** add or refine skills. Document intent → skill/agent mapping in `AGENTS.md` / `GEMINI.md`.

---

### B. Persona that calls another persona

A specialist reviewer that internally invokes another specialist persona when it sees adjacent code.

**Why it fails:**
- Personas were designed to produce a single perspective; chaining them defeats that
- The summary the calling persona passes loses context the called persona needs
- Failure modes multiply (which persona's output format wins? whose rules apply?)
- Hides cost from the user

**What to do instead:** have the calling persona *recommend* a follow-up audit in its report. The user or the Orchestrator runs the second pass.

---

### C. Sequential orchestrator that paraphrases

An agent that blindly chains spec → plan → build without user checkpoints.

**Why it fails:**
- Loses the human checkpoints that catch wrong-direction work
- Each hand-off summarizes context — accumulated drift over a long pipeline
- Doubles token cost: orchestrator turn + subagent turn for every step
- Removes user agency at exactly the points where judgment matters most

**What to do instead:** keep the user in the loop at key decision boundaries.

---

### D. Deep persona trees

A coordinator that calls a sub-coordinator that calls another coordinator that calls a specialist.

**Why it fails:**
- Each layer adds latency and tokens with no decision value
- Debugging becomes a multi-level investigation
- The leaf personas lose context to multiple summarization steps

**What to do instead:** keep orchestration depth at most 1 (main session / orchestrator → specialist personas). The merge happens in the main agent.

---

## Decision flow

When considering a new orchestrated workflow, walk this flow:

```
Is the work one perspective on one artifact?
├── Yes → Direct invocation. Stop.
└── No  → Will the same composition repeat?
         ├── No  → Direct invocation, ad hoc. Stop.
         └── Yes → Are sub-tasks independent?
                  ├── No  → Sequential user-driven steps (Pattern 4).
                  └── Yes → Parallel fan-out with merge (Pattern 3).
                           Validate against the checklist above.
                           If any check fails → fall back to single-persona skill (Pattern 2).
```

---

## When to add a new pattern to this catalog

Add a new entry only after:

1. You've used the pattern at least twice in real work
2. You can name a concrete artifact in this repo that demonstrates it
3. You can explain why an existing pattern wouldn't have worked
4. You can describe its anti-pattern shadow (what people will mistakenly build instead)

Premature catalog entries become aspirational documentation that no one follows.
