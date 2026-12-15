# Context evals

The goal is an eval a customer can use to decide whether AWS Context is worth
the investment for their own query agents. That means comparing it with the
cheaper alternatives they actually have, on their own data and questions,
with the full cost included.

This project grows out of an earlier prototype. That
prototype ran 30 questions against the tau-bench retail sample through four
versions of a Claude Agent SDK query agent: SQL only, plus the Glue catalog,
plus AWS Context, and Context's `AgenticRetrieve`. It's a good talking point,
but it isn't a basis for an investment decision.
[docs/eval-design.md](docs/eval-design.md) explains why and what to do instead.

## Harness

A `uv` tool CLI with five file-to-file commands (`build-set`, `run`, `grade`,
`report`, `economics`). The first four take the same backends: `--sql` (the
SQL engine) and `--llm` (the model), plus the knowledge sources: `--catalog`,
`--documents`, `--knowledge-base` and `--metrics`. Arms so far: `floor` (A),
`catalog` (B), `docs` (C), `kb` (D) and `metrics` (E). SQL answers are graded by result-set match, and text answers
by an LLM judge against atomic assertions.

Run the tracer bullet on the placeholder fixture, with local DuckDB and
recorded model responses, so there are no model or AWS calls:

```bash
uv sync
B="--sql duckdb:fixtures/placeholder/seed.sql --llm replay:fixtures/placeholder/cassette.jsonl"
uv run context-evals build-set --log fixtures/placeholder/query_log.jsonl --out results/sets/placeholder $B
uv run context-evals run --set results/sets/placeholder --run-id tracer $B
uv run context-evals grade --set results/sets/placeholder --run results/tracer $B
uv run context-evals report --set results/sets/placeholder --run results/tracer $B
uv run pytest
```

- `fixtures/placeholder/` is a stand-in until the synthetic benchmark exists
  (issue #3). To swap it, point `--sql duckdb:` at another seed script or
  `.duckdb` file, and `--log` at another query log.
- `--llm agent-sdk` uses real models through the Claude Agent SDK, with Claude
  Code's auth. Set `CLAUDE_CODE_USE_BEDROCK=1` and the AWS profile and Region you
  choose. `--llm record:<cassette>` does the same and records every response for
  replay.
- Arm B reads a catalog in the synthetic generator's `catalog.json` format
  (`--catalog`); arm C reads every `.md` and `.txt` file under `--documents`.
  If the documents are over arm C's cap of about 100k tokens, `run` stops until
  a person lists the ones to use in a file for `--documents-subset`; the arm
  is then flagged `truncated` in `run_config.json`. `run` runs the floor arm
  and every arm whose knowledge source is given, unless `--arms` says
  otherwise. `fixtures/knowledge/` holds a small catalog, documents, a
  metrics YAML and a hand-written cassette for arms B, C and E on the
  placeholder tables.
- Arm E reads a metrics YAML in the generator's format (`--metrics`, the
  generator's `metrics/metrics.yaml`, the same file AWS Context ingests) and
  serves it unchanged through `list_metrics` and `get_metric`. `get_metric`
  returns the metric's definition, the semantic models it uses, and its
  `meta.sql` compiled: parameters the agent passes, else their defaults. A
  placeholder with neither (the generator's `{{ plan_rates }}`, whose values
  are only in the finance wiki) stays in the SQL and is listed as unresolved.
  The run config records the YAML's hash, so a resume after it changes is
  refused.
- `run --models` lists the agent models (default `opus haiku`) and `build-set
  --writer-model` picks the question writer's (default `sonnet`). Both are
  recorded in the run and build configs.
- Model names are pinned to model IDs before anything runs (`models.py`):
  `opus`, `sonnet` and `haiku` mean `claude-opus-5-5`, `claude-sonnet-5-5` and
  `claude-haiku-5-5` on every machine, whatever its
  `ANTHROPIC_DEFAULT_*_MODEL` variables say. Full IDs and Bedrock IDs
  (`global.anthropic.claude-opus-5-5`) are used as given, and any other bare
  name is refused. Configs record both the name and the ID (`agent_model_ids`,
  `model_ids`), and each run record carries `model_id` and the models the SDK
  reports it used (`models_observed`), with each one's tokens, cost and share
  of cost (`models_usage`). A model that differs from the pinned one gets a
  warning; the runtime's background small model (the pinned `haiku`, or
  `ANTHROPIC_DEFAULT_HAIKU_MODEL` / `ANTHROPIC_SMALL_FAST_MODEL`) doesn't when
  the pinned model also ran. A resume whose models resolve to other IDs is
  refused.
- `grade --judge-model` picks the text-answer judge (default
  `global.anthropic.claude-sonnet-5-5`). It must be a pinned version and from a different model
  family from the agent; `grade` refuses otherwise. Judgements are cached in
  `results/judge_cache.jsonl` (`--judge-cache`), so regrading only pays for
  answers, questions or judge settings it hasn't seen.
- `fixtures/judge/` holds a text question and hand-written judge responses
  for the tests.
- Check the judge against people's grades on a graded run:
  ```bash
  uv run context-evals judge-sample --set results/sets/S --run results/R [--size 150] [--seed 0] [--blind]
  # people fill human_outcome (and optionally human_ratings) in results/R/judge_review.csv
  uv run context-evals judge-import --set results/sets/S --run results/R --file graded.csv [--grader NAME]
  ```
  The sample holds only judged answers (text questions in the main set):
  about `--size` drawn stratified by arm and judge outcome, plus every
  judgement whose reasoning contradicts its ratings or outcome. `--blind`
  hides the judge's view from graders. The import checks every row and writes
  nothing if one is wrong; rows left blank are skipped, so people can grade in
  batches. It records the agreement, with its interval, and the judge's model
  and prompt hash in `<set>/judge_validations.json`. `report` shows it and
  warns when the run's judge isn't the last one validated, or none was.
- Check the result-set matcher the same way, on the SQL answers it rejected:
  ```bash
  uv run context-evals matcher-sample --set results/sets/S --run results/R [--size 100] [--seed 0] [--final]
  # a data owner fills human_grade (acceptable or not_acceptable) and optionally cause
  # in results/R/matcher_review.csv
  uv run context-evals matcher-import --set results/sets/S --run results/R --file graded.csv [--grader NAME]
  ```
  The sample holds SQL answers the matcher graded `confident_error` that have
  a result set, about `--size` split equally across arms. Held-out answers are
  sampled only from a final run, with `--final`. The import records the share
  of rejections the owner accepted, the matcher's false-negative rate and how
  far it understates SQL accuracy, overall and per arm, with intervals, in
  `<set>/matcher_validations.json`. `report` shows it and warns when the
  matcher changed since its last check, or was never checked. An answer
  graded `acceptable` with cause `gold` means the frozen gold is wrong:
  `review-queue --run R` queues its question for owner review (reason
  `matcher_gold`).
- `run` does 3 trials per question, arm and model (`--trials`), then grades
  them and adds trials 4 and 5 (`--split-trials`) where the arms split. Run
  `grade` afterwards to grade the added trials.
- `run` is resumable: rerun it with the same `--run-id` and arguments after an
  interruption, and it skips the cells already in `runs.jsonl`. A resume may
  add `--arms` or `--models`; other settings must match. `--retry-failures`
  reruns cells that errored or timed out. `run` takes `grade`'s judge flags for
  the split step.
- `run --concurrency N` runs N cells at once, each its own isolated agent
  (default 1, one at a time; Q173). A resume may change it. Per-cell latency
  rises with concurrency because Athena queues queries, so compare latency
  only between runs at the same concurrency; the report says which it was.
  `--budget-usd X` stops starting cells once the model plus AWS cost recorded
  in the run reaches X, lets the cells in flight finish and exits non-zero;
  resume with a higher budget to continue. Every 25 cells, `run` prints the
  cells done and the cost so far to stderr. For example:

  ```bash
  uv run context-evals run --set results/sets/S --run-id R --concurrency 8 --budget-usd 500 ...
  ```
- Gold is a frozen result, so `run` checks it still describes the data. At the
  start and end of each `run`, it re-executes every SQL gold and writes to
  `gold_drift.jsonl` whether each result still matches the frozen one
  (`same`, `drifted` or `failed`). The report lists drifted questions under
  "Gold drift" in its disclosures. An unpinned run's tables leave them out
  and a pinned run's keep them; `--exclude-drifted` or `--keep-drifted`
  overrides that. `review-queue --run R` queues them for owner review (reason
  `drift`) so their gold is re-frozen. DuckDB has no time travel, so
  offline runs read the current data. On Athena they read a pinned snapshot
  (see "Run the arms on AWS").
- `build-set` drops DDL, DML and service-role queries, collapses reruns by
  query fingerprint and writes `traffic_share.json`. `--size N --seed S` draws
  N questions stratified by primary group; `--service-role-pattern GLOB`
  (repeatable) replaces the default service-role user patterns.
  `fixtures/demand/query_log.jsonl` is a log with machine traffic and reruns
  for exercising this.
- The query log is JSONL, one record per logged query: `sql`, `timestamp`
  (ISO 8601), `user` (user or role), `nearby_text` and `source`.
  `import-history` writes one from a customer's Athena or Redshift query
  history, with read-only calls and the profile and Region you name (there's no
  default profile):
  ```bash
  uv run context-evals import-history athena --profile P --region R [--workgroup WG ...] \
    [--since 2026-11-01 --until 2026-12-01] --out results/logs/athena.jsonl
  uv run context-evals import-history redshift --profile P --region R \
    (--cluster-identifier C [--db-user U | --secret-arn ARN] | --workgroup-name W [--secret-arn ARN]) \
    --database DB [--since ... --until ...] --out results/logs/redshift.jsonl
  ```
  The window defaults to the 30 days before now. Each adapter writes the
  successful queries the engine reports as reads (Athena `DML`, Redshift
  `SELECT`), with `nearby_text` null; `build-set` then drops DML and service
  roles as usual. Athena doesn't record who ran a query, so each execution is
  joined to the CloudTrail `StartQueryExecution` event that started it
  (`LookupEvents`, the Region's last 90 days); Athena itself keeps about 45
  days. `--users workgroup` takes the workgroup name as the user instead, and
  `--users none` leaves it empty, but traffic share needs distinct users, so use
  CloudTrail where you can. Redshift goes through the Data API: it runs one
  `SELECT` on `SYS_QUERY_HISTORY`, `SYS_QUERY_TEXT` and `PG_USER`, which needs
  a superuser or the `sys:monitor` role to see everyone's queries. Principals
  are reduced to role or user names so the service-role patterns match them; an
  IAM Identity Center role keeps its session name (`role/session`), and
  `--role-sessions` (Athena) does that for every role. `tests/test_history_smoke.py`
  runs both against real AWS when `CONTEXT_EVALS_AWS_PROFILE` and
  `CONTEXT_EVALS_AWS_REGION` are set (Redshift also needs
  `CONTEXT_EVALS_HISTORY_REDSHIFT_DATABASE` and a workgroup or cluster; see the
  file).
- `build-set` groups every fingerprint with an LLM, 25 per call
  (`--grouper-model`, `--group-batch-size`; `--grouper none` skips it). Each
  question gets the hardest capability it needs as its primary group, and the
  rest as secondary tags. Given `--catalog`, the question writer falls back to
  the same catalog arm B uses for queries with no nearby text (it never sees AWS
  Context, documents or any other source); each question's
  `writer_inputs` says what the writer saw. Questions that name a table or
  column, or use a relative date, are rejected and replaced.
- `report` averages each question's trials before averaging questions, and
  gives unweighted and traffic-weighted results with bootstrap intervals
  (`--resamples`, `--seed`), pass^k, accuracy by group, calibration, cost and
  latency, paired sign tests between arms, judge validation, eval overhead
  (judge and writer cost) and disclosures. `--router CHEAP EXPENSIVE` simulates arm H;
  `--router-escalate cannot_answer` (or `needs_clarification`) narrows which of
  the cheap arm's abstentions escalate (default: both).
  `fixtures/report/make_run.py OUT` writes a made-up multi-arm graded run to
  try it on. `report` also writes `report.json` with the same numbers.
- `economics --run RUN --worksheet W.yaml --hours H.csv` reads `report.json`
  and the customer's worksheet and curation-hours log. It writes the TCO per
  arm, the break-even volumes against arms C, D and E, `break_even.png` and a
  recommendation per primary group to `economics.txt` and `economics.json`.
  `economics --write-templates DIR` writes blank templates. Synthetic-benchmark
  curation hours are left out unless you pass `--include-synthetic-hours`,
  which marks the output not customer-facing. Numbers that rest on estimated
  AWS rates (there's no pricing run yet) are marked. To try it:
  ```bash
  uv run python fixtures/report/make_run.py results/econ-fixture --context-arms
  uv run context-evals report --set results/econ-fixture/set --run results/econ-fixture/run --router docs context
  uv run context-evals economics --run results/econ-fixture/run \
      --worksheet fixtures/economics/worksheet.yaml --hours fixtures/economics/curation_hours.csv
  ```
- `build-set` runs the automatic checks on every question: the gold runs and
  returns the same result twice, isn't empty or over `--max-gold-rows` (default
  100), isn't a duplicate, and a round trip reproduces it: another model
  (`--round-trip-model`, default `global.anthropic.claude-opus-5-5`, pinned and
  from another family than the writer) writes SQL from the question and the
  schema names, and its result must match gold. A question that fails any other
  check is excluded, logged in `build_log.jsonl` with the check it failed, and
  replaced. One that fails only the round trip stays as `needs-owner-review`
  and is listed in `owner_review_queue` in `build_config.json`, beside the
  round-trip pass rate per primary group. The rest are `auto-checked`. Each
  question's `checks` records the result of each one.
- `build-set` also writes robustness variants to `variants.jsonl`: a
  paraphrase (`--paraphrase-model`, default `sonnet`) and a deterministic typo
  copy of `--variant-fraction` (default 0.2, rounded down) of the questions,
  stratified by primary group and seeded by `--seed`. Held-out questions never get
  one; a question that expects an abstention gets only a typo variant. Each variant has
  `variant_of` and `variant_kind` and shares its source's gold. A paraphrase
  of a SQL question gets its own round trip; one that fails is queued for
  owner review. `run` and `grade` include variants; `report` keeps them out of
  every main number and shows them in a robustness section, each variant's
  accuracy next to its source's, per arm and model.
- `build-set --tickets FILE` adds questions from tickets and chat. The file is
  JSONL, one record per thread: `channel` (`ticket` or `chat`), `request` (what
  was asked), `reply` (the data team's answer), `resolution` (`answered`,
  `declined` or `clarification_requested`), and optionally `id`, `timestamp`,
  `user` and `source`. The full format is in `src/context_evals/tickets.py`.
  An answered record becomes a text question: the writer takes a reference
  answer and atomic assertions from the reply, for the text-answer judge, and
  a seeded 10% of text questions are queued for owner review (`text_gold`). A declined or
  clarification-requested record becomes a mined negative that expects a
  decline or a clarification, with `negative: {"origin": "mined"}`; the writer
  never sees its reply. Records that aren't data questions (access requests,
  say) are logged and skipped. A ticket that was answered with SQL belongs in
  the query log instead, with its text as `nearby_text`. Each usable record
  counts as one user in `traffic_share.json`, and `--size` draws only the
  query-log questions.
- `build-set --perturbed N` (default: 10% of the drawn SQL questions) makes up to N perturbed negatives from the
  answerable SQL questions, half with a constraint removed (expects
  clarification) and half asking for an attribute the schema doesn't have
  (expects a decline). Each carries `negative: {"origin": "perturbed",
  "perturbation", "base_id", "changed", "why"}` and is queued for owner review
  (`perturbed`). The perturber sees the question, its gold SQL and the schema
  names, never the catalog, documents or AWS Context. `fixtures/tickets/` has
  fixture tickets and a cassette for both; replay it after the placeholder
  cassette (`cat fixtures/placeholder/cassette.jsonl
  fixtures/tickets/cassette.jsonl > results/both.jsonl`), then `build-set
  --log fixtures/placeholder/query_log.jsonl --tickets
  fixtures/tickets/tickets.jsonl --perturbed 2 --llm replay:results/both.jsonl`.
- `build-set` splits off a held-out set (`--held-out N`, default 50, at most
  `--held-out-max-fraction` 0.2 of the set) into `held_out.jsonl`, stratified by
  primary group and seeded, and records its SHA-256 in `build_config.json`. A
  perturbed negative goes with its base question. `run` and `grade` leave it out
  and refuse it unless given `--final`; `run --final` runs the main set, the
  variants and the held-out set, and appends the run to
  `<set>/held_out_runs.jsonl`, so `report` can print the hash and whether the
  held-out set was run before. The placeholder fixture's three questions are too
  few to hold any out.
- `build-set` writes the owner-review queue to `<set>/owner_review.csv`. It
  holds a seeded 20% of each primary group (`--review-fraction`), the whole
  held-out set, and the questions the earlier steps queue. A data owner fills
  `decision` (`verified` or `rejected`) and may correct `expected_behavior`,
  `primary_group` and the gold, then:
  ```bash
  uv run context-evals review-import --set results/sets/S --file edited.csv --sql duckdb:... [--reviewer NAME]
  ```
  Edited SQL gold is run and frozen again; nothing is written if any row is
  wrong. Verified questions become `owner-verified`; rejected ones
  `owner-rejected`, which no run includes. Variants follow their source's edits
  and are dropped if it's rejected. `review-export --set S` rewrites the CSV
  with the decisions so far.
- After a run is graded, queue the questions most arms got wrong, which may
  have wrong gold:
  ```bash
  uv run context-evals review-queue --set results/sets/S --run results/R [--arm-share 0.5] [--min-arms 2] [--final]
  ```
  A question is queued as `disagreement` when at least `--min-arms` arms
  answered it and more than `--arm-share` of them got it wrong. Each arm's
  outcomes are averaged over its trials and models, and run failures don't
  count. Variants are left out, and held-out questions count only from a final
  run (`--final`). Questions already queued keep their reasons, and questions
  an owner already verified keep their decision; they're recorded as flagged
  instead of queued again. The command rewrites `owner_review.csv`.
  with the decisions so far. Each import saves a copy of its CSV in
  `<set>/owner_review_imports/`, numbered in import order.
- Rebuilding a reviewed set rewrites its questions and loses the imported
  owner edits, so `build-set` refuses an `--out` that holds any. It names the
  questions and stops before any model call. To rebuild anyway, pass
  `--overwrite-reviewed`, then import the saved CSVs again, in order:
  ```bash
  uv run context-evals build-set --log ... --out results/sets/S --overwrite-reviewed ...
  uv run context-evals review-import --set results/sets/S --file results/sets/S/owner_review_imports/001-edited.csv --sql duckdb:...
  ```
  Question ids are stable on a rebuild and importing is idempotent, so this
  reapplies the edits. `build-set` leaves `owner_review_imports/` alone. A row
  whose question the rebuild no longer queues stops the import, so check that
  the rebuild used the same log, seed and options.
- To use the set as a regression gate on the context, export it for AWS
  Context's built-in evaluation:
  ```bash
  uv run context-evals export-context-eval --set results/sets/S --out results/context-eval/scenarios.json [--final] [--variants]
  ```
  The command writes a file. It calls no AWS API and never starts an evaluation. Upload the file in the
  console's Evaluation tab, or pass its `scenarios` to `StartEvaluation` yourself, before and after a source
  sync or change set. Each question becomes a scenario with its id as `scenarioId`:
  - A SQL question's frozen gold result becomes the expected answer, and its rows become assertions.
  - A text question keeps its reference answer and assertions.
  - A question that expects a clarification or a decline says so.

  Owner-rejected questions are left out. Variants are left out unless you pass `--variants`. `--final`
  exports the held-out set alone and records the export in `held_out_runs.jsonl` as a held-out exposure,
  so export it only when reporting. More than 500 scenarios are split into stratified files of at most 500
  each (`-1-of-N.json`, seeded by `--seed`). `<stem>.manifest.json` says what each scenario is and what was
  left out. Each scenario is checked offline with botocore's validator before anything is written. The
  installed botocore has no `StartEvaluation` yet, so the check uses a shape taken from the User Guide.
- Everything a run writes goes to the git-ignored `results/` directory.

## Synthetic benchmark

`tallgrass-generate` writes the synthetic business (Tallgrass Equipment
Rental), mess included: 211 tables under obfuscated names (`ord_hdr`,
`c_stat_cd`), with the 18-table core, certified governed metric tables,
conflicting marts, distractor copies and adjacent-domain tables. It also writes
the catalog, 44 Markdown documents (about 55k tokens, stale pages included),
the metrics YAML and the knowledge map. It's deterministic for a seed, and it
runs locally with no AWS calls.

`tallgrass-demand` adds the demand: personas (simulated analysts with goals)
write a query log in the import format, plus tickets and chat to the data team,
into `demand/`. `tallgrass-leak-check` then flags written questions that state
a rule's mechanics (branch 900, the plan rate, the 15% cap) instead of the
business intent.

```bash
OUT=results/synthetic/tallgrass-seed0-scale0.01
uv run tallgrass-generate --seed 0 --scale 0.01   # about a second; --scale 1.0 is ~5.7M invoice lines, ~75s
uv run tallgrass-demand --generator-out $OUT      # demand/query_log.jsonl, tickets.jsonl, query_tickets.jsonl, personas.json
uv run context-evals build-set --log $OUT/demand/query_log.jsonl --sql duckdb:$OUT/tallgrass.duckdb --catalog $OUT/catalog.json ...
uv run tallgrass-leak-check --set results/sets/<name> --generator-out $OUT
```

`hidden/knowledge_map.json` says which source states which rule (current or
stale) and what each table is. `hidden/physical_names.json` maps the clean core
names to the physical ones; `context_evals.synthetic.naming.physical_sql`
translates clean-name SQL for tests and gold writing. Never give `hidden/` to
the persona generator or the question writer. The persona generator reads only
`manifest.json` (for the seed); the leak check reads the knowledge map, because
it checks the output rather than feeding the writer. `demand/` is never
uploaded to AWS.

`context-evals rule-probe` checks that the floor arm can't guess each rule
(#3). It builds one rule probe per rule and for M3 from the knowledge map, with
a gold computed on `--sql`, and puts each to the floor arm on Opus and Haiku, 3
trials each. Each probe gets a verdict: `pass` (no trial right), `rework` (any
trial right), `undetectable` (the naive reading gives the gold, so the probe
isn't run) or `incomplete`. Use `--build-only` to check the probes without
running an agent.

```bash
uv run context-evals rule-probe --generator-out $OUT --sql duckdb:$OUT/tallgrass.duckdb --build-only
uv run context-evals rule-probe --generator-out $OUT --sql duckdb:$OUT/tallgrass.duckdb --llm agent-sdk
```

### Owner review by an oracle agent (synthetic only)

On the synthetic benchmark the generator is the real data owner, so an oracle
agent does most of the owner review (#28, Q157). `oracle-review` makes one
isolated Agent SDK call per row of `<set>/owner_review.csv`. The oracle has the
answer key (`hidden/knowledge_map.json` and `hidden/physical_names.json`, in its
system prompt) and read-only tools: the generator's code, the documents and
catalog, `run_sql` on `--sql` pinned to the gold's snapshot and clock, and
`check_gold_sql`, which freezes a proposed gold exactly as `review-import`
would. It never sees agent answers or run results. Before any call, every
question `tallgrass-leak-check` would flag is queued with reason `leak_check`.

```bash
SET=results/sets/tallgrass-v1
OUT=results/synthetic/tallgrass-seed0-scale1
uv run context-evals oracle-review --set $SET --generator-out $OUT --sql athena:tallgrass/tallgrass --dry-run
CLAUDE_CODE_USE_BEDROCK=1 uv run context-evals oracle-review --set $SET --generator-out $OUT \
  --sql athena:tallgrass/tallgrass --profile <profile> --region <region> [--budget-usd 30] [--human-fraction 0.1] [--seed 0]
uv run context-evals review-import --set $SET --file $SET/oracle_review.csv --by oracle \
  --sql athena:tallgrass/tallgrass --profile <profile> --region <region>
# a person fills `decision` in $SET/owner_review_human.csv (saved as, say, human.csv), then:
uv run context-evals review-import --set $SET --file human.csv --sql athena:tallgrass/tallgrass \
  --profile <profile> --region <region> --reviewer <name>
```

- `oracle_review.csv` holds every row, with the oracle's `decision` (blank when
  it's unsure), its edits, and `oracle_verdict` (`verified`, `edited`,
  `rejected`, `unsure`), `oracle_confidence` (`high` or `low`),
  `oracle_reason` and `oracle_rules`. `oracle_review_log.jsonl` has each call's
  tool calls and cost, and `oracle_summary.json` the model, the cost and the
  counts by verdict.
- `owner_review_human.csv` is the person's queue: a seeded `--human-fraction`
  of the oracle's verified rows, and every row it edited, rejected, was unsure
  about or rated low confidence, plus every leak-check flag. `human_reasons`
  says why each row is there. `decision` is blank, `oracle_decision` shows the
  oracle's, and the editable columns hold its proposal, so `verified` with
  nothing changed confirms it. `original_gold_sql` is the gold before it.
- The oracle's decisions import as `oracle-verified` and `oracle-rejected`.
  The person's import after them sets `owner-verified` and `owner-rejected`
  and records whether it overrode the oracle. The person's answer always
  wins: importing the oracle's file again skips questions a person decided.
  The person's file is refused until the oracle's is imported.
- `--budget-usd` stops starting rows once that much is spent, counted across
  invocations. A rerun resumes where it stopped (`--redo` reviews every row
  again). The report's disclosures say how many questions the oracle verified,
  how many a person reviewed, and how many the person overrode.

#### Second opinion (Q163)

After the oracle's file is imported, `--second-opinion` has a fresh isolated
reviewer (the oracle's tools, answer key and isolation; by default the pinned
Sonnet 5.5) review every row the oracle edited, was unsure about or rated low
confidence. It never sees the oracle's verdict, reason or proposal: it's shown
the gold as built, before the oracle's edit. Code compares the two: they agree
when both verified, or both edited to SQL golds with the same frozen result
set (and the same expected behavior and group); a text gold agrees only when
both verified it.

When the oracle's import changed a row's primary group (alone, or with its
SQL gold), the group as built is lost (Q169, as-built source
`group_hidden`). The second reviewer then isn't shown a group and must name
one. The row agrees when its gold and the oracle's final gold give the same
frozen result set and the group it chose is the oracle's. Rows whose import
changed the expected behavior, and text golds, still go to the person as
`no_as_built`.

```bash
uv run context-evals oracle-review --second-opinion --set $SET --generator-out $OUT \
  --sql athena:tallgrass/tallgrass --dry-run
CLAUDE_CODE_USE_BEDROCK=1 uv run context-evals oracle-review --second-opinion --set $SET \
  --generator-out $OUT --sql athena:tallgrass/tallgrass --profile <profile> --region <region> \
  --model global.anthropic.claude-sonnet-5-5 [--budget-usd 15] [--seed 0] [--agreed-sample 10] [--spot-check 10]
uv run context-evals review-import --set $SET --file $SET/second_opinion.csv --by agreed \
  --sql athena:tallgrass/tallgrass --profile <profile> --region <region>
# then the person fills `decision` in the rewritten $SET/owner_review_human.csv and imports it without --by
```

- `second_opinion.csv` has both verdicts per row, `agreement` and
  `agreement_reason`, and `as_built` (where the gold as built came from). Rows
  the two agreed on, with the second reviewer confident (the oracle may have
  had low confidence, Q164), and not sampled for the person, have
  `decision = verified` and `settled = oracle-agreed`; `--by agreed` imports
  them as `oracle-agreed`.
- `owner_review_human.csv` is rewritten (the oracle's version is kept as
  `owner_review_human_oracle.csv`): every disagreement, every row where the
  second reviewer had low confidence or either was unsure, every row with no
  gold as built (`no_as_built`), every leak-check flag, a seeded
  `--agreed-sample` of the agreed rows and a seeded `--spot-check` of the
  oracle's high-confidence verifications, with the `second_*` columns beside
  the oracle's.
- `second_opinion_summary.json` records the requested model, its pinned
  `model_id`, the `models_observed` the SDK reported (a mismatch warns), the
  agreement rate by the oracle's verdict, and the cost. `--model` resolves
  through `models.py` for both the oracle and the second opinion, and
  `oracle_summary.json` records `model_id` and `models_observed` too.

#### Tie-break (Q170)

After the second opinion, `--tiebreak` has a third isolated reviewer (same
tools, answer key, isolation and prompt as the second; by default the pinned
Opus 5.5) review every row the second opinion sent to the person because the
two disagreed, or either was unsure or had low confidence. Rows also queued for
`no_as_built`, `leak_check`, `paraphrase_gold_changed` or
`second_not_reviewed`, and rows a person decided, are left alone. It is blind
to both earlier verdicts and sees the gold as built. Code settles a row when
the tie-breaker has high confidence and agrees, by the second opinion's rules,
with the oracle (whose gold stands) or with the second reviewer (whose gold the
import freezes again, recording `overrode_oracle`). Everything else stays with
the person.

```bash
uv run context-evals oracle-review --tiebreak --set $SET --generator-out $OUT \
  --sql athena:tallgrass/tallgrass --dry-run
CLAUDE_CODE_USE_BEDROCK=1 uv run context-evals oracle-review --tiebreak --set $SET \
  --generator-out $OUT --sql athena:tallgrass/tallgrass --profile <profile> --region <region> \
  [--model opus] [--budget-usd 10] [--seed 0] [--tiebreak-sample 5]
uv run context-evals review-import --set $SET --file $SET/tiebreak.csv --by tiebreak \
  --sql athena:tallgrass/tallgrass --profile <profile> --region <region>
# then the person's rewritten $SET/owner_review_human.csv, without --by
```

- `tiebreak.csv` has all three verdicts per row, `agrees_with_oracle`,
  `agrees_with_second` and `tiebreak_outcome` (`oracle`, `second` or `none`).
  Settled rows have `decision = verified` and `settled = oracle-tiebreak`;
  `--by tiebreak` imports them as `oracle-tiebreak`.
- `owner_review_human.csv` is rewritten from the second opinion's queue (kept
  as `owner_review_human_second.csv`) without the settled rows, except a seeded
  `--tiebreak-sample` of them, with the `third_*` columns added.
- `tiebreak_summary.json` records the model, its pinned `model_id`,
  `models_observed`, `models_usage`, the cost and the settled rows by outcome.

#### Settling with no person (Q171)

On the synthetic benchmark nobody reviews the person's queue. `review-settle`
ends the review in code:

- Rows the three reviewers couldn't settle become `contested`, recording
  every reviewer's candidate gold.
- Rows with no gold as built keep the oracle's decision.
- Samples keep their automated decisions.
- A person's English check (`english_check.csv`: `same`/`different` for a
  requeued paraphrase, `leaks`/`ok` for a leak flag; blank drops the row)
  keeps or drops paraphrases and leak-flagged questions.

```bash
uv run context-evals review-settle --set $SET --sql athena:tallgrass/tallgrass \
  --english $SET/english_check.csv --profile <profile> --region <region>
```

`settle_summary.json` lists each row's fate, the contested questions by
primary group and their candidate counts. `report` leaves contested questions
out of every headline number, main and held out. Its "Sensitivity to contested
gold" section scores them against each candidate gold, from the recorded
answers with no re-run. It shows each arm's accuracy and $/correct as a
worst-to-best range, and whether each pair of arms (and each arm against floor)
keeps its order.

## Synthetic benchmark on AWS

`infra/` is one CDK app (Python, its own `uv` project) that puts a generator
output directory on AWS. It has three stacks:

- `TallgrassData`: private S3 buckets (data lake, documents, Athena results,
  access logs), the Glue databases `tallgrass` and `tallgrass_staging`, the
  Athena workgroup `tallgrass` (engine version 3), and the uploads:
  `tables/*.parquet` to `raw/<table>/`, `documents/` to `documents/`, and
  `metrics/metrics.yaml` alone to `metrics/metrics.yaml.txt` (Bedrock
  knowledge bases don't take `.yaml`; the bytes are unchanged). Nothing else
  is uploaded, and never `hidden/`.
- `TallgrassKnowledge`: two Bedrock managed knowledge bases.
  `tallgrass-documents` reads `documents/` and is shared by arm D and AWS
  Context. `tallgrass-metrics` reads `metrics/` (the governed metric
  definitions) and is used only by AWS Context, so arm D never sees them.
- `TallgrassContextRoles`: the ingestion and data access roles that AWS
  Context's connections use, one pair per knowledge base.

AWS Context has no CloudFormation resources, so `tallgrass-context` creates
its three connections (catalog, documents, metrics) and the Agent Context
after the deploy.

The tests and `cdk synth` need no AWS credentials. The root `uv run pytest`
doesn't include them:

```bash
uv run tallgrass-generate --seed 0 --scale 1.0
cd infra
uv sync
uv run pytest
npx aws-cdk@latest synth -c outDir=../results/synthetic/tallgrass-seed0-scale1
```

### Deploy

Deploy to a dedicated account, so the pricing run (eval-design section 5) can
read AWS Context's costs off the bill. Replace `<profile>` with the named
profile for that account and `<region>` with its Region (AWS Context is in
us-east-1, us-west-2 and eu-west-1). Run everything from `infra/`.

1. Bootstrap CDK in the account and Region, once:
   `npx aws-cdk@latest bootstrap --profile <profile>`
2. Deploy all three stacks. The Region comes from the profile:
   `npx aws-cdk@latest deploy --all --profile <profile> -c outDir=../results/synthetic/tallgrass-seed0-scale1`
3. If Lake Formation governs the account's Data Catalog (not just
   `IAMAllowedPrincipals`), grant the identity you load with `ALL` on both
   databases, and the `GlueDataAccessRole` (from the `TallgrassContextRoles`
   outputs) `DESCRIBE` on `tallgrass` and `DESCRIBE` and `SELECT` on its
   tables. See the prototype's README for the commands.
4. Load the Iceberg tables and their catalog comments, and sync both
   knowledge bases (`sync-kb` syncs the documents one, then the metrics
   one). `--dry-run` prints the SQL without calling AWS:
   ```bash
   uv run tallgrass-load tables --out-dir ../results/synthetic/tallgrass-seed0-scale1 --profile <profile> --region <region>
   uv run tallgrass-load sync-kb --profile <profile> --region <region>
   uv run tallgrass-load verify --out-dir ../results/synthetic/tallgrass-seed0-scale1 --profile <profile> --region <region>
   ```
   `verify` is read-only. It checks row counts, comments, the uploaded keys
   (that the documents bucket holds only `documents/` and the metrics YAML
   under `metrics/`, and nothing from `hidden/`) and each knowledge base's
   last sync, which must have no failed documents.
5. Create the AWS Context resources. `plan` prints the requests. `create`
   does nothing without `--apply`. It stops if Glue catalog discovery is off
   for the account; `--enable-catalog-discovery` turns it on. If you created
   the Agent Context before the metrics knowledge base existed, `create`
   adds the `tallgrass-metrics` connection and updates the Agent Context's
   mappings to all three connections; it doesn't make a second one.
   ```bash
   uv run tallgrass-context plan --profile <profile> --region <region>
   uv run tallgrass-context create --profile <profile> --region <region> --apply
   uv run tallgrass-context verify --profile <profile> --region <region>
   ```
   From this point AWS Context spends agent-units as it ingests.

### Run the arms on AWS

Once the benchmark is loaded, the harness can use the real backends: Athena
as the SQL engine (`--sql athena:<workgroup>/<database>`), Glue for arm B
(`--catalog glue:<database>`), the knowledge base for arm D
(`--knowledge-base <ID>`) and AWS Context for arms F and G
(`--agent-context <ID>`). Each needs `--profile` and `--region`; nothing
falls back to a default profile or Region. The workgroup and database are
both `tallgrass`. The knowledge base ID is the `KnowledgeBaseId` output of
`TallgrassKnowledge`, and the Agent Context ID is printed by
`tallgrass-context verify`, or you can look it up by its name, `tallgrass`. Run from the repo root:

```bash
KB=$(aws cloudformation describe-stacks --stack-name TallgrassKnowledge --profile <profile> --region <region> \
  --query "Stacks[0].Outputs[?OutputKey=='KnowledgeBaseId'].OutputValue" --output text)
AC=$(aws context list-agent-contexts --profile <profile> --region <region> \
  --query "items[?name=='tallgrass'].id" --output text)
OUT=results/synthetic/tallgrass-seed0-scale1
AWS_B="--sql athena:tallgrass/tallgrass --catalog glue:tallgrass --documents $OUT/documents --knowledge-base $KB --agent-context $AC --profile <profile> --region <region>"
uv run context-evals run --set results/sets/tallgrass --run-id tallgrass-aws --llm agent-sdk $AWS_B
uv run context-evals grade --set results/sets/tallgrass --run results/tallgrass-aws $AWS_B
```

To run only the AWS Context arms (with the floor arm to compare against),
add `--arms floor context agentic`.

- Arm F (`context`) gets `search_context` (`SearchAgentContext`),
  `explore_context` (`TraverseAgentContext`) and `search_documents`. That
  tool retrieves from every knowledge base the Agent Context maps and returns
  5 passages, as arm D does. Arm G (`agentic`) gets `ask_context`
  (`AgenticRetrieve`, with trace emission off). Both keep the same `run_sql`
  as every other arm; neither gets `ExecuteSql` as a tool.
- Each `AgenticRetrieve` call is charged to arm G at an estimated 0.83
  agent-units ($0.033), in `aws_cost_usd`, until a pricing run measures it.
- To run every arm on AWS Context's `ExecuteSql` instead of Athena, use
  `--sql execute-sql:$AC/tallgrass`. The harness quotes identifiers and
  rewrites table names to Glue table ARNs the same way for every arm. Use it
  for every arm or for none.
- The identity needs `context:GetAgentContext`, `context:GetConnection`,
  `context:SearchAgentContext`, `context:TraverseAgentContext` and
  `context:AgenticRetrieve` on the Agent Context, plus `bedrock:Retrieve` on both
  knowledge bases (add `context:ExecuteSql` for the `execute-sql` engine).
  The arms never call `PutTrace`, `StartEvaluation`, change sets or curation
  proposals.

- Athena runs one read-only query at a time: anything but a single `SELECT`
  or `WITH` is refused before it reaches Athena. A query is stopped after
  120 s, and a result over 10,000 rows is an error rather than a silent
  truncation. Each run record keeps the agent's Athena query IDs
  (`sql_query_ids`), the bytes they scanned and the harness's own rerun
  (`result_query_id`).
- On Athena, `build-set` reads each Iceberg table's current snapshot id from
  its `$history` metadata table. That's one read-only query. The build records
  the snapshot on every question (`snapshot`) and in `build_config.json`, and
  freezes gold at that snapshot. `run` then pins every arm's SQL, and its own
  reruns, to that snapshot: the shared SQL path adds
  `FOR VERSION AS OF <snapshot id>` to each pinned table. Agents write plain
  table names, and an AS OF clause an agent writes itself is refused.
  `run_config.json` records the snapshot, so a resume against another one is
  refused. `ExecuteSql` has no time travel, so a set built on Athena falls back
  to reading the current data there, and `run` warns. `tallgrass-load tables
  --replace` recreates the tables and their snapshots are lost, so rebuild the
  set afterwards: a pinned `run` refuses to start once its snapshot can't be
  read.
- With `--documents`, `--knowledge-base` must hold exactly the same documents,
  all indexed, so arms C and D see the same knowledge. Otherwise every
  command stops and says what differs; run `tallgrass-load sync-kb`.
- Calls are counted per run and API: `athena`, `glue:GetTables`,
  `glue:GetTable`, `bedrock-agent-runtime:Retrieve`, `SearchAgentContext`,
  `TraverseAgentContext`, `RetrieveKnowledgeBase`, `AgenticRetrieve` and
  `ExecuteSql`, plus arm E's local `semantic-layer:ListMetrics` and
  `semantic-layer:GetMetric` at $0. Failed calls are counted too. Add
  `--metrics $OUT/metrics/metrics.yaml` to run arm E beside them.
- Smoke tests against the deployed benchmark run only when you name the
  profile and Region:
  `CONTEXT_EVALS_AWS_PROFILE=<profile> CONTEXT_EVALS_AWS_REGION=<region> uv run pytest tests/test_aws_smoke.py`
  (add `CONTEXT_EVALS_DOCUMENTS=$OUT/documents` to check the knowledge
  base's documents too). They run a few small Athena queries and one
  Retrieve. Once `tallgrass-context create` has run, they also exercise AWS
  Context. That spends about 1.05 agent-units ($0.04), for one search, one
  traversal and one `AgenticRetrieve`.

### Curate the Agent Context by file (curate)

The console has no edit controls, so curation is an edits file (YAML) applied
through the API with `CreateChangeSet` (#28, Q153). Each entry updates an
entity's attributes, or adds or removes a relationship, and cites its source.
A source is a document under `--documents` or `catalog:<table>[.<column>]` from
arm B's catalog, so the Agent Context holds only what the other arms can see.
Edits go into AWS Context only, never Glue (Q152). `fixtures/curation/edits.yaml`
is an example. `propose` runs one isolated agent that reads the documents, the
catalog and the Agent Context (read-only) and writes the file (Q154). A person
reviews `plan` before `apply`.

```bash
D="--documents results/synthetic/tallgrass-seed0-scale1/documents --profile <profile> --region <region>"
CLAUDE_CODE_USE_BEDROCK=1 uv run context-evals curate propose --out results/curation/edits.yaml $D
uv run context-evals curate plan --edits results/curation/edits.yaml $D    # read-only
uv run context-evals curate apply --edits results/curation/edits.yaml $D   # asks first; --yes to skip
```

- `plan` finds each entity by exact name and type with `SearchAgentContext`,
  and a column (`{column: table.column}`) through its table's `HAS_COLUMN`
  edges. A missing or ambiguous match refuses the whole file. It prints each
  entry's current value, the new value and the source. Its calls are
  `SearchAgentContext`, `TraverseAgentContext` and `GetChangeSet`.
- `apply` plans, asks, and sends one `CreateChangeSet` (split past 1,000
  operations). It prints each change set's status. A `PENDING` change set
  waits under Curation → Changes to review. It appends a record per entry to
  `applied.jsonl` beside the edits file, and a re-apply skips what's recorded
  or already in effect. Search lags a few minutes behind a change, so run
  `plan` again later to confirm.
- `propose` defaults to `opus`, 150 turns and a $15 budget, and keeps the
  proposals made before it stops. A turn is one model response, however many
  tool calls it makes: that's what the CLI's cap counts. The SDK's `num_turns`
  counts the prompt plus every tool result, so it can pass the cap (#28).
  `propose_summary.json` records both, as `model_turns` and `num_turns`, and
  `stop` is `max_turns` or `max_budget_usd` when a cap ends the run. Its tool
  calls go in `propose_log.jsonl`, and
  its model, cost, turns, tokens and AWS Context calls in
  `propose_summary.json`.
- `--catalog` defaults to `catalog.json` beside `--documents`. Nothing printed
  or written holds a node ID unscrubbed, because node IDs carry the account ID.
  `apply` also needs `context:CreateChangeSet`.

### Freeze the curated Agent Context (context state)

After you curate `tallgrass`, it stays frozen until every arm and the
`--final` run are done (#28; method in `docs/eval-design.md`, "First full run:
curation (#28)"). `record` reads its curated state and writes
`results/curation/context_state.json`. That covers mappings, connections,
change sets and their operations, curation proposals, mapped ontologies,
curation policies and import tasks. `check` reads the state again, prints
what changed by section and exits 1 on any change. `run --context-state`
records the state's hash in `run_config.json` and refuses to start, or to
resume, against a changed Agent Context. It checks again when the run ends,
and the report discloses the hash and the checks. Every call is a Get or List
call.

```bash
C="--run-dir results/curation --profile <profile> --region <region>"
uv run context-evals context-state record $C   # once curation ends; --agent-context-id ID for another one
uv run context-evals context-state check $C
uv run context-evals run ... --context-state results/curation/context_state.json
```

`record` warns about anything that could change the state by itself: trace
analysis on, a connection's sync schedule, proposals pending review and
running tasks. Settle those before recording. It refuses to overwrite a record
without `--overwrite`. The identity also needs `context:ListChangeSets`,
`context:ListChangeSetOperations`, `context:ListCurationProposals`,
`context:ListOntologies`, `context:GetOntology`, `context:ListCurationPolicies`
and `context:ListTasks`.

### Disclose the curation in the report and its cost in the TCO

`report --curation results/curation` reads the curation directory:
`propose_summary.json`, every `applied.jsonl` under it (a staged apply in a
subdirectory counts too) and, if present, `context_state.json`. When arm F or
G ran, the disclosures get a `Curation` line: who curated, the model, its
turns and tool calls, the model cost plus the AWS Context calls (repriced at
the run's AWS rates), the edits published and their change sets, the
documents read, and the human review hours from `--hours` (the curation-hours
rows with `arm=context`, `phase=setup`). It also says whether the curated
state is the one the run checked with `--context-state`. Without `--curation`
the line says curation isn't recorded. The record goes into `report.json`, and
`economics` adds the curator's cost to arms F and G's setup as
`curation_agent`. `economics --curation DIR` reads a record directly instead.
Log each hour of curation review twice, once with `arm=context` and once with
`arm=agentic` (Q160), so arm G's setup carries it as arm F's does; the
disclosure reads only the `context` rows.

```bash
uv run context-evals report --set S --run R --curation results/curation --hours curation_hours.csv
uv run context-evals economics --run R --worksheet W.yaml --hours curation_hours.csv
```

The curator's dollar cost stays in customer-facing TCO, but synthetic hours
don't. The agent's cost is what the same agent would cost a customer, while a
person who built the benchmark curates faster than a customer's team would.

### Price AWS calls from the bill (pricing run)

`pricing-run` measures what each AWS call costs (#27; method in
`docs/eval-design.md`, "Pricing run (#27)"). `calls` makes N calls of one API
against the benchmark and records them. `derive` reads Cost Explorer for each
UTC day with calls and writes `results/pricing/<id>/rates.json`. Cost
Explorer's unit of isolation is the UTC day, so `calls` refuses to put two
APIs billed under the same operation on one day (Search and Traverse both bill
as `SearchTraverse`). Keep measurement days free of reloads, syncs and eval
runs.

```bash
P="--run-id pr1 --profile <profile> --region <region>"
uv run context-evals pricing-run calls $P --api SearchAgentContext --n 200 --not-before <day1>T00:05:00Z
uv run context-evals pricing-run calls $P --api AgenticRetrieve --n 50
uv run context-evals pricing-run calls $P --api ExecuteSql --n 200
uv run context-evals pricing-run calls $P --api TraverseAgentContext --n 200 --not-before <day2>T00:05:00Z
uv run context-evals pricing-run calls $P --api bedrock-agent-runtime:Retrieve --n 200
# at least 24 h after day 2 ends (3 Cost Explorer requests, $0.03):
uv run context-evals pricing-run derive $P
uv run context-evals run ... --aws-rates results/pricing/pr1/rates.json
```

`derive` also needs `ce:GetCostAndUsage`. `run --aws-rates` prices any API
that the run didn't measure at its estimate, and says which.

To reload after regenerating, redeploy with the new `outDir`, then run
`tallgrass-load tables --replace` and `sync-kb`.

To tear down: delete the Agent Context and the three connections
(`aws context delete-agent-context` / `delete-connection`), then
`npx aws-cdk@latest destroy --all --profile <profile> -c outDir=...`. The buckets are
retained; empty and delete them yourself.

## Docs

- [docs/eval-design.md](docs/eval-design.md): limits of the prototype, design
  for a decision-grade eval, and the open questions.
- [docs/prototype-notes.md](docs/prototype-notes.md): prototype results and
  lessons learned that carry over.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the LICENSE file.
