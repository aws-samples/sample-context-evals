# Glossary

## Arm

One agent configuration under test. Every arm is the **floor arm** plus exactly one
knowledge source; arms are not cumulative. All arms share the agent's model, base
prompt, SQL tool, turn budget and timeout.

_Avoid:_ tier, configuration, variant.

## Floor arm

The arm with SQL access and schema names only, and no other knowledge source
(arm A). Every other arm is built on it.

_Avoid:_ baseline (the prototype used "baseline" for this; "baseline" also means
"the arm we compare against", which may be a different arm).

## Knowledge source

What an arm adds to the floor arm: a data catalog, documents in the prompt, a
knowledge base, a semantic layer, or AWS Context. It includes how that knowledge
is retrieved, so retrieval done by AWS Context's own model counts as part of the
knowledge source.

## Answer status

What the agent says it did with a question: `answered`, `needs_clarification` or
`cannot_answer`. The agent reports it; the grader doesn't infer it.

## Expected behavior

What a question's gold says the right response is: answer it, ask for
clarification, or decline. Ambiguous and unanswerable questions expect something
other than an answer.

## Outcome

The grade one answer gets. Exactly one of these five:

- **Correct:** the answer matches gold, or the answer status matches the expected
  behavior.
- **Partial:** part of the answer is right. Counts as not correct.
- **Confident error:** the agent answered and the answer is wrong.
- **Wrong abstention:** the agent asked for clarification or declined when an
  answer was expected, or abstained the other way from the one expected
  (declined an ambiguous question, or asked for clarification on an
  unanswerable one).
- **Run failure:** the agent errored or timed out without returning an answer
  status. Counts as not correct, but isn't a confident error; its rate is
  reported separately.

_Avoid:_ verdict, score (for a single answer).

## Judge validation

A check of the text-answer judge against people's grades on a sample of one
graded run's judged answers: about 150 stratified by arm and judge outcome,
plus every **self-contradicting judgement**, one whose reasons say the
opposite of its ratings or outcome. It records the judge-human agreement
and the judge it validated (model, prompt and schema).

## Matcher check

A check of the result-set matcher against a data owner's grades on a sample,
stratified by arm, of the SQL answers it graded confident errors. It records
the matcher's **false-negative rate** (acceptable answers it rejected, over
all acceptable answers) and the matcher version it checked.

## Question

One item in an eval set: the natural-language question, its gold, its expected
behavior, its primary group, its source and its verification status.

_Avoid:_ scenario (AWS Context's built-in evaluation uses "scenario"; keep that
word for its format), test case, item.

## Gold

The reference a question is graded against. For SQL questions it's a query plus
its frozen result set; for text questions it's a reference answer plus atomic
assertions.

_Avoid:_ ground truth, expected answer.

## Data snapshot

The version of the tables a question's gold was frozen against: on Iceberg, each
table's snapshot id, recorded on the question as its `snapshot`. A **pinned**
run makes every arm read that snapshot. Engines without time travel can't pin.

## Gold drift

A SQL gold whose query, run again during a run, no longer returns its frozen
result. That happens when the data changed, or when a pin doesn't hold. Drifted
questions are flagged in the report.

## Question source

Where a question came from: query history, a ticket or chat message, or an agent
trace. Query history yields gold SQL directly; the others need gold written.

## Verification status

How far a question's gold has been checked. **Auto-checked:** passed the
automatic checks only. **Needs owner review:** (`needs-owner-review`) passed
every automatic check except the round trip, so it stays in the set but is
queued for a data owner. **Owner-verified:** a data owner confirmed it, possibly after correcting its gold, expected behavior or
primary group. **Owner-rejected:** a data owner rejected it; it stays on file for the record, but no run
includes it. **Oracle-verified** and **oracle-rejected** (`oracle-verified`, `oracle-rejected`): the same, decided
by the **oracle agent** instead of a person. Synthetic benchmark only, where the generator's answer key is the
real data owner (Q157). A person's decision, imported later, replaces the oracle's. **Oracle-agreed**
(`oracle-agreed`): verified because the oracle agent and an independent **second reviewer**, which never saw the
oracle's verdict, agreed on the gold by a rule computed in code (`oracle-review --second-opinion`, Q163).
Synthetic benchmark only; a person's decision still replaces it. **Oracle-tiebreak** (`oracle-tiebreak`):
verified on a question the oracle and the second reviewer left to a person, because a third, blind
**tie-breaker** agreed with high confidence, by the same rules, with one of them (`oracle-review --tiebreak`,
Q170). The gold kept is that reviewer's; when it is the second reviewer's, the question records that it
overrode the oracle. Synthetic benchmark only; a person's decision still replaces it. **Contested**
(`contested`): synthetic benchmark only (Q171), a question whose gold the oracle, the second reviewer and the
tie-breaker couldn't settle, and no person reviewed. It records each reviewer's candidate gold
(`owner_review.candidates`, one per distinct frozen result). It still runs and is graded, but is left out of every
headline number and scored in the **sensitivity range** instead. **Paraphrase-verified**
(`paraphrase-verified`): a paraphrase variant a person checked means the same as its source (the English check,
Q171); its gold is its source's.

## Sensitivity range

On the synthetic benchmark (Q171), each arm's accuracy and cost per correct answer over the headline questions
plus the **contested** ones, with every contested question scored against each of its candidate golds, worst
case and best case (`report`'s sensitivity section). For a pair of arms, both are graded against the same
candidate per question, so the range of their difference says whether the ranking, and each arm against floor,
holds whichever candidate is right.

## Oracle agent

On the synthetic benchmark, an isolated agent that reviews the owner-review queue with the generator's answer
key (`hidden/`, the generator's code) and read-only SQL, never seeing agent answers or run results
(`oracle-review`). A person then reviews a sample of its verifications and everything it disputed or was unsure
about. Customer sets have no answer key, so they still need data owners.

## Eval-set builder

The tool that turns question sources into an eval set with little manual work:
it mines sources, writes the questions, checks the gold and queues a sample for
owner review.

## Query fingerprint

A logged query with its literals stripped and formatting normalized, so reruns
of the same query count as one.

## Traffic share

A primary group's share of real demand, counted in distinct users per query
fingerprint: the sum of those counts over the group's fingerprints, out of the
same sum over all human (non-machine) query traffic. A user rerunning one query
counts once. Each question asked in a ticket or chat counts as one user asking
one query.

## Perturbed question

An ambiguous or unanswerable question made by changing an answerable one, as
opposed to a **mined** question taken from a real source.

## Variant

A paraphrase or typo copy of a main-set question, made to measure robustness.
It shares its source question's gold, expected behavior and primary group, and
records which question it came from and its kind (`paraphrase` or `typo`).
Variants run like any question but are reported only in the robustness
section, never in the main numbers.

_Avoid:_ calling an arm a variant; and perturbed question, which is a
different question with a different expected behavior.

## Held-out set

About 50 questions set aside before any tuning. Every one is owner-verified, and
nobody looks at them until reporting. Only a **final run** includes them.

## Final run

A run given `--final`: the main set plus the held-out set, recorded in the set's
ledger of final runs so the report can say whether the held-out set was run before.

## Owner-review queue

The questions a data owner is asked to check, each with the reasons it's queued:
a sample of each primary group, the whole held-out set, every question the
automatic checks couldn't vouch for (a failed round trip, LLM-written text gold, a
perturbed question, an unchecked paraphrase), and, after a run, every question
most arms got wrong.

## Synthetic benchmark

A made-up business with deliberately messy data and unguessable rules, used for
demos and for checking the method. Its questions come from a simulated query log
produced by **personas** (simulated analysts with goals), run through the same
eval-set builder customers use.

## Knowledge map

For each business rule and metric in the synthetic benchmark, the record of which
knowledge sources state it and whether each statement is current or stale. It
explains why an arm won or lost on a question. The persona generator never sees it.

## Rule probe

A design-time question that hinges on one business rule, put to the floor arm to
check the rule can't be guessed. A rule whose probe is ever answered correctly is
reworked or dropped. Probes are never eval questions.

_Avoid:_ calling a probe a question; questions are eval-set items.

## Calibration

Whether the agent's answer status fits what it actually knows: declining when it
should, and rarely making a confident error.

_Avoid:_ using "calibration" for measuring AWS prices; that's a **pricing run**.

## Pricing run

A run of one arm by itself, so the bill shows only that arm's usage. It measures
agent-units per API call, and every other run is priced at those rates.

## Question group

The kind of question, such as single-table lookup or governed metric. Each
question has exactly one **primary group**, the hardest capability it needs, and
may carry secondary tags. Traffic weights apply to primary groups.

_Avoid:_ category, type.
