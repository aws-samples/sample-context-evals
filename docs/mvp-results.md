# MVP results: the first full run on the synthetic benchmark

This is the results write-up for the first full run (#28), which checked the eval method end to end before
any customer pilot. Every number here is from the synthetic benchmark, a fictional business, so nothing
here is customer data. How the eval works and why is in `docs/eval-design.md`. The decisions made during
the run (Q157–Q179) are recorded there, in "The first full run: decisions, results and lessons (#28)". What
to try next is in `docs/improving-accuracy.md`.

The full reports are git-ignored run output under `results/`, not in this repo:
`results/full-v1/report.txt` (the main set), `results/final-v1/report.txt` (the main and held-out sets) and
`results/economics/economics.txt` (illustrative economics).

## Summary

- **AWS Context is the clear winner among the knowledge sources.** On Opus 5.5, AWS Context's tools (arm F)
  answer 57.7% of the main set correctly, against 40.3% with no knowledge source: +17.4 points, p < 0.0001.
  No other knowledge source adds more than 7 points. The held-out set agrees.
- **The lead comes from business rules.** They're 78% of traffic, and they're where every arm does worst.
  Context doubles the floor there (47% against 22%), but it still gets most of them wrong.
- **Context on Haiku beats every other arm on Opus.** Haiku 5.5 with Context gets 48.0%, more than any
  non-Context arm on Opus, at $0.034 per correct answer against $0.20–0.46.
- **Context's own agentic retrieval (G) ties with the agent using Context's tools (F).** The difference is
  under 2 points and not significant on either model.
- **The router (H) barely helps.** The cheap agent seldom admits it doesn't know, so there's little to
  escalate.
- **Confident errors dominate.** Every arm is confidently wrong on 41–62% of runs. On the illustrative
  economics, that makes every arm lose money at the midpoint values, though Context's arms lose least.
- **Accuracy is low in absolute terms because the benchmark is built to be hard.** The differences between
  arms are what it measures; the absolute rates don't carry over to a customer.

## What was tested

- **Data.** "Tallgrass", a fictional business from the seeded generator: about 15 core tables made messy to
  200+ (obfuscated names, `_v2`, backup and staging decoys, soft-deleted and test rows), business rules that
  contradict common sense, 44 policy documents (some stale), and conflicting metric definitions with one
  governed. It's served by Athena over Iceberg, pinned to one data snapshot.
- **Questions.** 303 questions written from simulated analysts' query logs and tickets, without consulting
  AWS Context. The main set has 227 questions and the sealed held-out set 53, after contested questions are
  left out. Paraphrase and typo variants of the main set test robustness.
- **Gold.** Frozen result sets. With no data owner, the gold was reviewed by an oracle agent holding the
  generator's answer key, then a blind second reviewer, then a blind tie-breaker (Q157–Q171). 21 questions
  they couldn't settle are left out of the headline and scored as a sensitivity range.
- **Arms.** Each arm is the floor plus one knowledge source; model, prompt, SQL tool, a 25-turn budget and a
  300 s timeout are shared.

  | Arm | Knowledge source |
  |---|---|
  | A floor | Schema names only |
  | B catalog | Glue descriptions and column comments |
  | C docs | All 44 policy documents in the system prompt (about 56k tokens, not truncated) |
  | D kb | A Bedrock knowledge base over the same documents |
  | E metrics | The semantic layer's governed metrics, through tools |
  | F context | AWS Context, through its search and traverse tools |
  | G agentic | AWS Context's AgenticRetrieve, through one tool |
  | H router | Simulated offline: the floor's answer, escalated to F or G when the floor abstains |

  AWS Context was curated once, by an agent, from the documents: 135 edits for $1.80. It wasn't curated
  from traces.
- **Models and trials.** Every arm ran on Opus 5.5 and Haiku 5.5, 3 trials per question, rising to 5 where
  the arms split.
- **Scale and cost.** 23,114 runs. Running the arms cost $1,834: $1,556 for the main set and variants, and
  $277 for the held-out set. Building and reviewing the set cost about $35 more (the question writer, the
  oracle, the second reviewer and the tie-breaker), and a cost-measurement slice before the run cost $47.

## Headline results

Main set, 227 questions, every question counted once. Accuracy is pass@1. pass^3 is the share of questions
answered correctly on all three trials.

| Arm | Opus accuracy | 95% CI | pass^3 | Confident errors | $/correct | Haiku accuracy | Haiku $/correct |
|---|---|---|---|---|---|---|---|
| A floor | 40.3% | [35.2, 45.5] | 36.9% | 55.4% | $0.198 | 33.6% | $0.010 |
| B catalog | 45.3% | [40.1, 50.7] | 41.9% | 50.3% | $0.245 | 40.4% | $0.011 |
| C docs | 44.8% | [39.2, 50.5] | 37.7% | 54.1% | $0.425 | 36.0% | $0.108 |
| D kb | 38.5% | [33.2, 43.7] | 32.2% | 59.7% | $0.464 | 38.9% | $0.031 |
| E metrics | 40.0% | [34.9, 45.4] | 34.8% | 49.8% | $0.235 | 36.4% | $0.011 |
| **F context** | **57.7%** | [52.3, 63.2] | 48.7% | 41.2% | $0.255 | **48.0%** | $0.034 |
| G agentic | 55.9% | [50.7, 61.4] | 45.2% | 42.9% | $0.260 | 46.0% | $0.152 |
| H floor→context | 42.1% | [36.7, 47.2] | 38.2% | 57.5% | $0.229 | 34.1% | $0.018 |

Weighted by traffic, every arm scores lower, because business rules carry 78% of traffic: Opus F 54.2%,
floor 34.2%.

### Against the floor

Paired tests on the same questions (sign test, Holm-corrected across all pairs):

| Arm | Opus Δ | 95% CI | Holm p | Haiku Δ | 95% CI | Holm p |
|---|---|---|---|---|---|---|
| B catalog | +5.0 | [2.2, 8.0] | 0.003 | +6.8 | [3.5, 10.5] | 0.004 |
| C docs | +4.6 | [−1.0, 10.2] | 1.0 | +2.5 | [−2.8, 8.0] | 1.0 |
| D kb | −1.8 | [−6.9, 3.3] | 1.0 | +5.4 | [1.7, 9.4] | 0.72 |
| E metrics | −0.3 | [−4.1, 3.7] | 1.0 | +2.8 | [−0.4, 6.3] | 1.0 |
| F context | +17.4 | [12.8, 22.2] | < 0.0001 | +14.4 | [10.2, 18.9] | < 0.0001 |
| G agentic | +15.7 | [11.1, 20.3] | < 0.0001 | +12.4 | [8.5, 16.4] | < 0.0001 |

Only F, G and the catalog beat the floor significantly on both models. The F and G leads hold whichever
candidate gold the contested questions are scored against.

### Held-out set

53 questions, sealed at build time and run once (hash checked in the report).

| Arm | Opus | 95% CI | Haiku | 95% CI |
|---|---|---|---|---|
| A floor | 37.4% | [27.5, 47.5] | 30.2% | [23.4, 37.7] |
| B catalog | 41.1% | [29.8, 52.8] | 40.4% | [31.3, 51.3] |
| C docs | 48.3% | [37.7, 60.4] | 33.6% | [25.3, 43.0] |
| D kb | 37.0% | [27.5, 47.5] | 40.4% | [32.5, 50.2] |
| E metrics | 41.5% | [30.9, 52.8] | 34.7% | [26.4, 43.8] |
| F context | 50.9% | [40.0, 63.0] | 46.0% | [36.6, 56.2] |
| G agentic | 52.1% | [41.1, 63.4] | 47.5% | [38.5, 57.0] |

The ordering matches the main set: F and G lead on both models, by 13.6 to 17.4 points over the floor. With 53
questions the intervals are wide. On Opus, docs-in-prompt (48.3%) can't be told apart from F and G here.

## By kind of question

Opus accuracy by primary group. Groups with fewer than 20 questions have wide intervals.

| Group | Traffic | Questions | A floor | B catalog | C docs | D kb | E metrics | F context | G agentic |
|---|---|---|---|---|---|---|---|---|---|
| business-rule | 78.4% | 147 | 22.4% | 28.6% | 41.6% | 30.1% | 24.5% | 47.1% | 46.7% |
| governed-metric | 9.2% | 27 | 85.2% | 88.9% | 30.4% | 23.0% | 65.9% | 90.4% | 86.7% |
| ambiguous | 3.8% | 17 | 81.2% | 82.4% | 77.6% | 88.2% | 88.2% | 87.1% | 77.6% |
| join | 3.7% | 14 | 65.7% | | 48.6% | | 52.9% | 58.6% | |
| unanswerable | 2.8% | 14 | 52.9% | | 52.9% | | 71.4% | 65.7% | |
| single-table | 2.1% | 6 | 83.3% | | 83.3% | | 76.7% | 80.0% | |

Blank cells are in the report; they weren't needed for this summary.

- **Business rules decide the result.** They're 65% of the questions and 78% of traffic, and about 81% of
  F's misses. Every arm does badly there: F's 47% is the best. Half of F's answers on business rules
  (51.5%) are confidently wrong.
- **Having the rules isn't enough.** Docs-in-prompt has every policy document in the prompt and still gets
  42% of business rules.
- **Stale documents hurt.** On governed metrics, the two document-based arms (C 30%, D 23%) do far worse
  than the floor (85%). The documents include stale and conflicting metric definitions, and agents that read
  them pick the wrong one. Context holds the governed definition and doesn't have that problem.
- **The semantic layer abstains instead.** Arm E gets 66% of governed metrics on Opus with only 3% confident
  errors: it loses accuracy by declining, not by answering wrongly.

## Other findings

- **F against G.** G minus F is −1.8 points on Opus (CI [−5.2, +1.7], p = 0.65) and −2.0 on Haiku
  (CI [−5.5, +1.4], p = 0.25). On the held-out set G is ahead by about 1 point. Both are our agent; they
  differ only in whether it retrieves from Context itself (F) or delegates retrieval to AgenticRetrieve (G).
  They disagree on many questions (on Opus, G better on 36 and worse on 41), so they reach answers by
  different routes. G costs more on Haiku ($0.070 a question against $0.016) because AgenticRetrieve's model
  calls are charged to it; on Opus the two cost about the same.
- **The router.** Escalating from the floor to F or G when the floor abstains adds about 2 points on Opus and
  0.5 on Haiku. The floor abstains on only 12–14% of questions, and most of its errors are confident, so
  they're never escalated.
- **Calibration.** No arm asks for clarification often enough. On questions that need clarification or
  should be declined, arms A–G abstain 51–85% of the time. Wrong answers to answerable questions are almost
  always confident, not abstentions: arms abstain on 0–11% of answerable runs.
- **Robustness.** Paraphrases and typos change accuracy by a few points at most, and only two drops are
  significant: the KB on Haiku with typos (−4.8 points) and the floor→context router on Haiku with
  paraphrases (−5.1). Context is as robust as the rest.
- **Question-writer inputs.** Questions written from analysts' requests are easy for every arm (the Opus floor gets
  88%), while questions written from SQL and schema alone are hard (25–41% on Opus). 87 questions were
  written with the catalog as a fallback, which could favor arm B (ADR 0003); B still trails F.
- **Cost and latency.** Context adds about $0.07 a question on Opus over the floor, almost all of it model
  tokens (AWS Context calls are under $0.01 a run), and little latency (p50 33 s against 30 s). G and the document arms are the slowest (p50 about 45 s against 30 s for the
  floor on Opus, at concurrency 24–32).

## Measurement quality

- **Matcher.** No answer was a text answer, so the LLM judge was never used and there's no judge to validate.
  The result-set matcher was checked instead: a person graded 60 of its rejections, and its false-negative
  rate is 4.2% (Q175, Q178). That pulls every arm's accuracy down slightly, likely by a similar amount.
- **Gold.** No data owner verified the gold; the oracle, second reviewer and tie-breaker did. Of the
  main and held-out questions, 148 are oracle-verified, 44 settled by two reviewers agreeing, 19 by the tie-breaker,
  and 69 are auto-checked only. The 21 contested questions shift each arm's accuracy by 1–4 points, and every
  conclusion above holds across that range.
- **Stability.** The data snapshot, the curated Context state and every gold result were checked at the
  start and end of each run and didn't change. Run failures were under 0.5% in every arm.

## Economics (illustrative)

`economics` ran on a worksheet of made-up values (Q179): $100 an hour, 10,000 questions a month, and a value
and an error cost for each kind of question. It shows how the decision behaves, not what it is for any
customer.

- At the midpoint values every arm loses money, because confident errors cost more than correct answers
  earn. F loses least on both models (Opus −$860k a month against the floor's −$1.46M).
- F and G break even against the best of docs, KB and metrics at about 1–9 questions a month, so their fixed
  costs don't matter at any real volume.
- The router never beats the cheaper arms.
- A per-kind plan (Context for business rules only when values are high and errors cheap, metrics or the
  catalog elsewhere) nets a small profit at the midpoints. It assumes questions can be routed by kind in
  production, which the eval didn't test.

The decision for a customer turns on their cost of a confident error more than on AWS Context's price.

## What this does and doesn't show

It shows:
- The method works end to end: build the set from simulated demand, review gold, run seven arms on two
  models, grade, and price.
- On a benchmark whose rules can't be guessed, AWS Context gives a large, robust gain over every
  alternative, on both models, at a cost per correct answer close to the floor's.

It doesn't show:
- How accurate Context would be for a customer. The benchmark is adversarial by design, and the gold wasn't
  verified by a data owner.
- The value of curating from traces, permission-aware retrieval, shared governed definitions, lineage, or
  multi-turn follow-ups. None was measured.
- Whether a tuned prompt, more curation or formal rule definitions would close the gap on business rules.
  `docs/improving-accuracy.md` proposes experiments.
- Real economics. Those need the customer's worksheet and logged curation hours.
