# Problem-Domain Alignment Questions & Agreed Decision Rules

These five problem-domain rules were agreed upon before architecture and implementation to establish a shared understanding of how every campaign request should be evaluated alongside the client's objective, secondary metric requirements, `as_of` cutoff, and campaign constraints.

---

## Q1 — Pending or Incomplete Secondary Evidence

**Question:** Often an ad looks cheaper (or is the only remaining option in a market), but its secondary metric—like 7-day uninstall rate or return rate—is still `pending` as of the `as_of` cutoff (sometimes arriving before `decision_deadline`). Should we strictly treat any ad with an unconfirmed secondary metric as unfundable today—leaving that money unallocated rather than risking a limit breach—and only note in the explanation whether it is worth revisiting once settled?

**Agreed Answer:** Yes. Ads with unconfirmed secondary metrics must not receive funding. Leave unsupported dollars unallocated today and note in the rationale whether and when a pending candidate would be worth revisiting once settled.

---

## Q2 — Budget Allocation Priority When Multiple Options Qualify

**Question:** When multiple eligible markets or multiple ads within a market pass the secondary metric limit, should we fund strictly in rank order of the client's primary objective (filling the strongest qualifying placement up to its scope or ad spend cap before moving to the next best qualifying option, and only spilling into a runner-up ad in the same market if an ad-specific cap leaves unused eligible capacity), rather than splitting budget proportionally across passing ads?

**Agreed Answer:** Yes. Budget must be allocated in strict primary-objective priority, subject to eligibility and spending caps—funding the strongest qualifying ad/scope up to its binding cap and only spilling over to a runner-up qualifying ad in the same market when an ad-specific cap leaves eligible capacity and budget available.

---

## Q3 — Keeping Today's Rollout Spend Separate from Proposed A/B Tests

**Question:** Some requests ask for both today's rollout allocation and a proposed future A/B test with stated per-arm costs, fees, or a date when the test result is needed. Should today's funded allocations strictly cover confirmed rollout bookings only—never deducting proposed test spend from the rollout—and evaluate whether the proposed test fits using the leftover `unallocated_budget_usd` and the delivery + reporting timeline?

**Agreed Answer:** Yes. Confirmed rollout spending must remain separate from proposed A/B test spending. Evaluate test budget and timeline feasibility separately against the remaining `unallocated_budget_usd` and delivery/reporting window.

---

## Q4 — When to Recommend Creative Edits, Peer Ideas, or Future Tests

**Question:** Some client requests are pure budget-allocation decisions, while others ask for a creative edit, new brief, or follow-up test—sometimes involving a peer ad or a past A/B test where multiple things changed at once. Should we leave creative recommendations and test proposals empty when the request doesn't call for them, and whenever we do use A/B or peer evidence, strictly refuse to credit a single creative element from a confounded test or treat an incomparable peer ad as a direct performance benchmark?

**Agreed Answer:** Yes. Creative recommendations and test proposals must be evidence-based (and left empty when the request does not call for them). Do not make unsupported claims from confounded tests or treat incomparable peer ads as direct performance benchmarks.

---

## Q5 — Answering Specific Stakeholder Sub-Questions & Calling Out Traps

**Question:** Beyond choosing which ads to fund, almost every client request asks a specific business question—such as a return-rate stress test ("what if one more order is returned?"), a percentage-point cushion against the limit, a combined multi-market rate, or why a headline number (clicks, installs, form fills, or an ineligible audience) is misleading. Should we treat directly answering every embedded stakeholder question with exact figures and cited records as just as mandatory as getting the allocation amounts right?

**Agreed Answer:** Yes. Every stakeholder sub-question must be answered explicitly, with accurate calculations and evidence references, including calling out traps such as vanity metrics, ineligible scopes, exact boundary operators (`>=` vs `<=`), and confounded claims.

---

## Summary of Consistent Decision Rules

1. Ads with unconfirmed secondary metrics must not receive funding.
2. Budget must be allocated in strict primary-objective priority, subject to eligibility and spending caps.
3. Confirmed rollout spending must remain separate from proposed A/B test spending.
4. Creative recommendations and test proposals must be evidence-based. Do not make unsupported claims from confounded tests or incomparable peer ads.
5. Every stakeholder sub-question must be answered explicitly, with accurate calculations and evidence references.

---

## Confirmed Step 1 / Step 2 Architecture & Workspace Decisions

- **Temporal Filtering Strategy:** Load raw campaign evidence into the Current Campaign Workspace; apply `as_of` cutoff filtering per case later during case querying/decisioning.
- **Workspace Database Location & Git Tracking:** Keep the workspace database under `workspace/` (`workspace/current_campaign.sqlite`) and ignore `workspace/` in `.gitignore`.
- **SQLite Foreign Key Enforcement:** `PRAGMA foreign_keys = ON` must be enabled and verified on every SQLite connection, not just during database creation.

