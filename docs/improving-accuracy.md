# Improving query success: analysis for future experiments

**Status: analysis, not results.** This doc reads the first full run (#28, `full-v1`) for clues about how a
query agent built on AWS Context could answer more questions correctly. It proposes hypotheses and the
experiments that would test them. Nothing here has been run. `docs/eval-design.md` stays the plan of record,
and an experiment below that adds an arm or changes a shared setting is recorded there as a departure before
it runs.

The numbers are from the `full-v1` report (summarized in `docs/mvp-results.md`), Opus 5.5 unless stated, on the main set of 227 questions with
contested gold left out.

## Where the errors are

Arm F (AWS Context through its tools) answers 57.7% of the main set correctly, against the floor's 40.3%.
Most of the remaining 42% is in one primary group.

| Primary group | Traffic share | Questions | Floor | Docs (C) | KB (D) | Metrics (E) | Context (F) | Agentic (G) |
|---|---|---|---|---|---|---|---|---|
| business-rule | 78.4% | 147 | 22.4% | 41.6% | 30.1% | 24.5% | 47.1% | 46.7% |
| governed-metric | 9.2% | 27 | 85.2% | 30.4% | 23.0% | 65.9% | 90.4% | 86.7% |
| ambiguous | 3.8% | 17 | 81.2% | 77.6% | 88.2% | 88.2% | 87.1% | 77.6% |
| join | 3.7% | 14 | 65.7% | 48.6% | — | 52.9% | 58.6% | — |
| unanswerable | 2.8% | 14 | 52.9% | 52.9% | — | 71.4% | 65.7% | — |
| single-table | 2.1% | 6 | 83.3% | 83.3% | — | 76.7% | 80.0% | — |

A dash means the figure wasn't pulled for this note; it is in the report.

- **Business rules are about 81% of F's misses.** F gets 47.1% of 147 business-rule questions, about 78
  misses out of about 96 on the whole set. Improving those questions is how the overall rate moves.
- **Most of F's wrong business-rule answers are confident.** Of its answers there, 51.5% are confident
  errors. The agent almost never asks for clarification or declines, so the errors look like answers.
- **The rules are reachable, but often not applied.** Docs-in-prompt (C) has every policy document in front
  of the agent and still gets only 41.6%. Having a rule available isn't enough.
- **Stale or conflicting knowledge hurts.** On governed metrics, docs (30.4%) and the KB (23.0%) do far
  worse than the floor (85.2%). The benchmark's documents include stale and conflicting metric
  definitions, and an agent that reads them picks the wrong one. Context, which holds the governed
  definition, doesn't have that problem (90.4%).
- **Join questions may be slightly worse with Context** (58.6% against 65.7%). With 14 questions the
  intervals overlap widely, so treat this as something to check, not a finding.

### A correction to an earlier argument

An earlier reading of these results said governed metrics score high "because the rule is executable". The
table doesn't support that on its own. The floor gets 85.2% on governed metrics with no definitions at all,
so these questions may simply be easier: the governed metric may be guessable from the table names. And arm
E, which serves the metric definitions as a tool, gets 65.9% on Opus. Its confident-error rate is only 3%,
so it loses accuracy by abstaining, not by answering wrongly. Whether executable definitions help is still a
hypothesis (H2), and experiment 3 below tests it.

### How much of the gap is measurement

- The result-set matcher's false-negative rate is 4.2% (Q178). That's a small drag, likely similar across
  arms.
- 26 contested questions are left out of the headline and scored as a sensitivity range. F's lead holds
  across that range.
- The synthetic business is adversarial by design. Its rules contradict common sense, it has 200+ tables
  with `_v2`, backup and staging decoys, and some documents are stale. A customer's rules may be easier to
  guess, or messier in other ways. The absolute accuracy here doesn't carry over to a customer; the
  differences between arms are what the benchmark is for.

## Hypotheses

**H1. Most business-rule failures fall into a few causes, each with a different fix.**

| Cause | What it looks like in a run | Likely fix |
|---|---|---|
| Rule never retrieved | No tool call returns the rule | Better linking from entities to rules (ontology), curation |
| Retrieved but misapplied | The rule is in a tool result, the SQL is wrong | Executable definitions, prompt, self-check |
| Wrong table | SQL reads a decoy, backup or staging table | Authoritative-table marking, ontology |
| Missing a standing filter | Soft-deleted or test rows not excluded | Filtered views, default filters |
| SQL bug | Logic is right, the SQL is wrong | Self-check, more turns |
| Gold is wrong | The agent's answer is defensible | Gold review |

**H2. Rules encoded as executable definitions are applied more reliably than rules written as prose.** An
executable definition is a governed metric, a view or a query template that carries the rule's logic, so the
agent selects from it or calls it instead of turning prose into SQL. It should help most with "misapplied"
and "missing filter" failures.

**H3. A formal ontology helps the agent find the right entities and rules, but not apply them.** By an
ontology we mean entities, their relationships, the authoritative table for each, and links from each entity
to the rules that govern it. It should help with "never retrieved" and "wrong table" failures, and do little
for "misapplied" ones. H2 and H3 are complementary: the ontology routes the agent to the definition, and
the definition applies the rule.

**H4. Curating from failing traces is the largest single lever for Context.** We measured Context after one
curation pass. The report lists curation from traces as value it doesn't measure. Repeated rounds, where
failing questions become curation proposals and change sets, should raise F and G without touching the agent.

**H5. Telling the agent to look things up before writing SQL raises F's accuracy.** The base prompt is
shared and neutral across arms, by design. A production prompt for Context would tell the agent to look up
the rules and governed definitions first, prefer authoritative tables, and check the result against the
definition before answering.

**H6. Fewer confident errors are worth more than a few points of accuracy.** With about half of
business-rule answers confidently wrong, the cost of an error dominates the economics (Q179). An agent that
checks its own answer, and asks for clarification when a rule is ambiguous, should turn some confident errors
into abstentions. It would also give the cheap-first router (arm H) something to escalate: the floor
abstains on only 12–14% of questions today.

**H7. Combining knowledge sources beats any single one for some groups.** Arms add exactly one source each,
by design (ADR 0001). The per-group table suggests sources help with different questions, though the
documents also carry the stale definitions that hurt governed metrics. A combination would need the governed
definition to win when the two disagree.

## Proposed experiments

In order: each tells us what the next one should be.

1. **Failure analysis of F and G (no new spend).** Classify every business-rule miss in `full-v1` by H1's
   causes, from the recorded tool calls, SQL and answers. Pick a sample to check by hand. The mix of causes
   decides which of experiments 2–5 come first. Also check how many misses hit the turn budget (25) or the
   timeout (300 s), and look at the 14 join questions.
2. **Curation rounds (H4).** Turn the failures from experiment 1 into curation proposals, apply them, and
   rerun F and G on the main set. Measure the gain per round and the curation hours per round, since hours go
   into the TCO. Curation proposals, change sets and `PutTrace` change state or spend money, so they run only
   when the user asks.
3. **Ceiling experiment for formal knowledge (H2, H3).** On the synthetic benchmark only, use the
   generator's answer key to formalize the business rules two ways: as an ontology that links entities to
   rules and authoritative tables, and as executable definitions (metrics or views). Load each into Context
   as a variant, and run F on each. This gives an upper bound for each approach, not a customer estimate: a
   customer would have to build the formal model by hand, and that cost belongs in the TCO.
4. **Prompt tuning for Context (H5, H6).** A Context-specific prompt that adds "look up first", "prefer
   authoritative tables", a self-check, and a rule to ask for clarification. This breaks the shared-prompt
   invariant, so it's a separate experiment, not a change to arm F. To compare arms fairly afterwards, give
   the strongest alternative (C) the same tuning effort.
5. **Combined sources (H7).** Context plus docs, with an instruction that the governed definition wins.
   This is a new arm outside ADR 0001's single-source design, recorded as such.

## Keeping the measurement honest

- Iterate on the main set or a slice. A 30-question slice cost about $47 per round on every arm; running
  only F and G costs less. The full run cost about $1,556.
- Run the held-out set once, at the end, for whichever configuration is chosen. Tuning against it would
  invalidate the held-out numbers.
- Report each change's gain together with its cost: model and AWS spend per question, and curation or
  engineering hours. A gain that costs more to build than it returns doesn't change the recommendation.
- Report confident-error rate alongside accuracy for every experiment, since H6 predicts they can move
  separately.
- Keep the ceiling experiment (3) labelled as synthetic-only. A customer pilot can't use an answer key.
