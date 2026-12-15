# Notes from the prototype

The prototype was an earlier, unpublished harness. It used the tau-bench
retail sample Agent Context in us-west-2: 9 Glue tables, 15 glossary terms, and
a Bedrock knowledge base with the store policy, table docs and support chats.

## Results (run `full-1`, 30 questions, 1 trial, Opus agent, Sonnet judge)

| Arm | Simple | Join | Semantics | Unstructured | All | $ per question | $ per correct |
|---|---|---|---|---|---|---|---|
| SQL only | 100% | 100% | 70% | 0% | 70% | 0.018 | 0.026 |
| + Glue catalog | 100% | 100% | 60% | 0% | 67% | 0.024 | 0.036 |
| + Context tools | 83% | 100% | 100% | 100% | 97% | 0.031 | 0.032 |
| SQL + AgenticRetrieve | 100% | 88% | 100% | 100% | 97% | 0.047 | 0.048 |

Percentages are the share of answers the judge rated fully correct.

- **The catalog added cost and no accuracy,** because the sample's comments were
  already clean and the schema fit in the prompt.
- **The SQL-only agent guessed common rules correctly.** It got "only pending
  orders can be cancelled" right and flagged it as an assumption. It failed on
  rules specific to this store, such as refund timing and whether a processed
  order's address can be changed.
- **AgenticRetrieve cost the most.** At an estimated ~0.83 agent-units per call,
  it was about half of that arm's cost per question.
- **Two of the misses weren't real agent errors.**
  - The judge marked a correct answer as partial; its own explanation said the
    answer was correct.
  - One question was worded ambiguously ("shipped to"), and the agent's reading
    was fair.

## AWS Context's built-in evaluation

Source: AWS Context User Guide, chapter "Evaluating context".

**Where it lives**

- Console: the Evaluation tab.
- API: `StartEvaluation`, `GetEvaluation`, `ListEvaluations`, `DeleteEvaluation`.
- The MCP server doesn't expose it.

**What it evaluates**

- It runs each scenario through `AgenticRetrieve`, as the caller, and grades the
  answer with Bedrock AgentCore batch evaluation.
- Judges: `Builtin.Correctness`, `Builtin.GoalSuccessRate`,
  `Builtin.Faithfulness`.
- Metric: `RETRIEVAL_LATENCY_MILLISECONDS`.
- It does not run your agent, compare configurations, check SQL results, or
  report tokens or cost.

**Scenario format**

- Fields: `scenarioId`, `query`, `groundTruth.expectedResponse.text`,
  `groundTruth.assertions[].text`.
- Limits: 1–500 scenarios per run; at most 3 evaluations in progress per account
  and Region.
- botocore 1.44.21's `context` model has no evaluation operations, so there's no
  service model to check the shape against. `export-context-eval` (#26) vendors
  this shape for offline validation.

**Results**

- `GetEvaluation` returns summary scores.
- Per-scenario scores are only in CloudWatch Logs.
- AWS Context keeps no baseline. Keep the scenario set in source control and
  compare runs yourself.

**When to use it**

- As a regression gate on the context: run the same scenarios before and after
  a source sync or change set, or in a test Agent Context before promoting.

**Caveats**

- Evaluation sessions from every caller in the account and Region go to one
  shared log group.
- Evaluation retrievals are not stored as traces for trace analysis.

## Pricing as of December 2026

Source: https://aws.amazon.com/data/context/pricing/

- **Agent-units:** $0.04 each. Units per API aren't published.
- **Units per call,** derived from the page's worked examples:
  - Agentic Retrieval ≈ 0.83
  - Graph Search ≈ 0.19
  - Graph Traversal ≈ 0.03
  - Feedback Agent ≈ 0.31
- **Graph storage:** $5 per GB-month for non-structured sources. Free for
  supported AWS structured sources.
- **Trial:** 3,750 agent-units, one-time, within the first 30 days.
- The page doesn't say how ExecuteSql, the underlying query engine or Bedrock KB
  retrieval are billed.

## Measured units per call (pricing run, #27)

How AWS Context shows up in billing (read-only Cost Explorer, December 2026):

- `ce get-cost-and-usage` filtered to SERVICE `AWS Context` gives daily usage by
  OPERATION: `AgenticRetrieval`, `ExecuteSQL`, `SearchTraverse`,
  `GraphCreation`, `GraphCuration` and `GraphStorage`.
- Search and Traverse share one operation, `SearchTraverse`, so they have to be
  measured on different UTC days.
- The usage type is `<region>-AWS-Context:Consumption-based:Agent-Operation:Trial`.
  UsageQuantity is agent-units. UnblendedCost is $0 on the free trial, so rates
  are priced at the $0.04 list price.
- Ingestion bills as `GraphCreation` and `GraphCuration`. But the day the Agent
  Context was created also had about 52 units of `AgenticRetrieval` and 30 of
  `ExecuteSQL` that our calls seemed not to explain. The pricing run later showed
  quiet days bill nothing, so those were calls made that day (smoke tests and
  checks), not ingestion. Measurement days still need no reload or sync.
- Hourly granularity isn't available without new infrastructure, and Cost
  Explorer lags by up to about 24 hours. Each request costs $0.01.

Measured units per call, pricing run `pr-2026-12` (2026-12-10 and 2026-12-11, us-west-2, derived
2026-12-13 from `results/pricing/pr-2026-12/rates.json`). Priced at the $0.04 list price; the trial billed $0.

| API | Billed as | Calls (ok) | Units per call | $ per call (list) | Estimate it replaces |
|---|---|---|---|---|---|
| SearchAgentContext | SearchTraverse | 200 | 0.0487 | $0.00195 | 0.1875 units |
| TraverseAgentContext | SearchTraverse | 199 of 200 | 0.0236 | $0.00094 | 0.03 units |
| AgenticRetrieve | AgenticRetrieval + KB retrieval | 50 | 1.0148 | $0.04295 | 0.83 units |
| ExecuteSql | ExecuteSQL | 200 | 0.1532 | $0.00613 | not published ($0) |
| bedrock-agent-runtime:Retrieve | KB retrieval (USD) | 200 | n/a | $0.00100 | not published ($0) |

- **A managed knowledge base bills under its own service,** `Amazon Bedrock Managed Knowledge Base`, not
  `Amazon Bedrock`: usage type `<region>-Knowledge-Base:Consumption-based:Retrieval` at $0.001 per retrieval
  request, and a separate `...:Storage` usage type of about $0.00003 a day (upkeep, not per call). derive now
  queries both services and leaves Storage out of the match.
- **AgenticRetrieve retrieves from the mapped knowledge bases on the account's bill:** 50 calls made 118
  KB retrievals ($0.118), about 2.4 per call, adding $0.0024 to its $0.0406 of agent-units. This confirms
  keeping Bedrock `Retrieve` off AgenticRetrieve's day (Q141).
- **ExecuteSql adds no Athena cost:** no Amazon Athena charge on its day (Q144).
- **Quiet days bill nothing.** 2026-12-12, with no calls, had no AWS Context usage, and day 2 had no
  AgenticRetrieval or ExecuteSQL. So the unexplained units on 2026-12-08 were calls made that day, not
  background usage.
- Search costs about a quarter of the published estimate; AgenticRetrieve about 20% more.

## Practical lessons

**YAML**

- An unquoted ` #` starts a comment. Questions containing order ids like
  `#W1013897` were silently truncated. Quote every question string, or use JSON.

**`ExecuteSql`**

- Double-quote every identifier, because unquoted identifiers are upper-cased.
- Reference tables by their quoted Glue table ARN, and list every table in
  `tables`.
- The engine rejects correlated subqueries in the SELECT list.
- It looks like DuckDB under a PostgreSQL dialect: `count_star()` shows up as a
  column name.
- The prototype let agents write `FROM "orders"` and rewrote that to the ARN, so
  the quirk didn't add noise to the comparison.

**`CreateAgentContext` ontology mappings** (found setting up the Tallgrass benchmark)

- Name AWS managed ontologies by full ARN, with an empty account segment:
  `arn:aws:context:<region>::ontology/data`. A bare ID like `data` resolves to
  the managed ontology on reads (`GetOntology`), but on a write it counts as a
  customer-owned ontology. A `GLUE_DATA_CATALOG` mapping then fails with
  "Custom ontologies are supported only on Bedrock Knowledge Base connections".
- `GetAgentContext` returns no MCP server URL.
- `ListTasks` on a new Agent Context is empty, so ingestion progress can't be
  read. `SearchAgentContext` returned nothing just after creation and found
  the documents on a later try, so retry a search before suspecting a fault.

**Reading curated state** (botocore 1.44.21's `context` model, checked offline for #28)

- `ListChangeSets` and `ListCurationProposals` require `status`, so listing everything takes one call per
  status: 6 for change sets (`DRAFT` to `FAILED`) and 7 for proposals (`PENDING_REVIEW` to `ARCHIVED`).
- `ListChangeSetOperations` takes a change set ID and returns one of `put`, `update` or `delete` per item,
  each naming a node or edge and its properties. Up to 100 per page.
- `ListOntologies` covers the whole account and takes no Agent Context. The Agent Context names its
  ontologies in `connectionMappings[].ontologyMappings`, and `GetOntology` returns the Turtle `source`,
  `version` and draft `revisionId`.
- `ListCurationPolicies` and `ListTasks` take an Agent Context. `ListTasks` lists only imports (data
  dictionary, verified queries, ontology), not connection syncs.
- `GetConnection` returns a `syncSchedule` (`HOURLY` to `MONTHLY`, or cron). A scheduled sync would change a
  frozen Agent Context.
- `GetAgentContext` returns `traceAnalysisConfig`. When it's `ENABLED`, other callers' traces can create
  curation proposals.
- Every list operation has a botocore paginator.
- What changes on curation (which timestamps, revisions or versions move) is unverified. See the open
  question in `eval-design.md`.

**Editing through `CreateChangeSet`** (botocore's `context` model and the User Guide's manual-edits pages,
checked offline for #28)

- The console shows no edit controls (no Graph explorer → Edit entity), so every edit goes through the API.
- A request carries 0 to 1,000 `operations`. Each is a union of `put`, `update` or `delete`, and each names
  an `entity`: either `nodeId`, or `edgeId: {from, to}`. `properties` is a map of up to 50 values, each
  wrapped in one member (`stringValue` up to 2,048 characters, `longValue`, `boolValue`, `doubleValue`,
  `stringListValue`, and so on).
- `update` merges into the stored node, and `put` replaces it, so `put` drops what you leave out. Both create a
  node that doesn't exist.
- AWS Context builds a node's ID from `nodeType` and the identity properties under its ontology's ID rules. It
  ignores `entity.nodeId`, which in an update is a placeholder that must differ per node. The User Guide's
  worked example (retrieval instructions) sends the real node ID and `nodeType` plus the identity property.
- An edge names its type in `properties.edgeType`, which is required, isn't stored, and can't be `MAPPED_TO`.
  It's uppercase `::` segments, such as `HAS_COLUMN`. A `delete` of an edge needs `edgeType` too.
- The response holds `id` and `status`: `PUBLISHED` (applied) or `PENDING` (a curation policy holds it). The
  default policy holds only trace analysis and ontology grounding, so a direct change normally publishes at
  once. `clientToken` (1 to 64 printable characters) makes a retry safe.
- `ListChangeSetOperations` returns a node put's `nodeId` as a placeholder `~operations/<index>`, so a change
  set can't tell you which node it wrote. Search for the node afterwards instead. Search lags a change by a
  few minutes.
- `SearchAgentContext` results are flat: `nodeId`, then `properties` with `nodeType`, `name` and
  `description`. A table's node ID was checked live: `glueTable:` followed by the URL-encoded Glue table ARN, with
  the account ID inside it. Scrubbing must decode it first: the 12 digits sit between `%3A`s, so a `\b`
  pattern misses them. Look-alike tables (`ord_hdr_test`, `_bkp_`, `_v2`) come back for the same query.
- `SearchAgentContext` takes a `filter` (`equalTo`, `in`, `andAll`, ...). The User Guide filters on the key
  `entityId`. No other filter key is documented.

**Found live applying the first curation (2026-12-13)**

- **A change set may touch entities of only one source:** "A change can touch entities of at most one
  source". For Glue, a source is one table (the table node and its columns). `curate apply` sends one change
  set per table, and a relationship between two tables' columns alone; that works.
- **The managed `data` ontology's ID rules and edge types are in `GetOntology`'s `template`** (JSON), not its
  `source` (it has none: "This ontology version has no uploaded source document"). Table: `glueTable:${tableArn}`;
  column: `glueColumn:${tableNodeId}:${name}`. So an update that sends back `tableArn`, or `tableNodeId` and
  `name`, keeps the node's identity; checked live, no duplicate node appeared.
- **A join between columns is `AWS::CONTEXT::JOINS_TO`** ("dataset joins to another dataset, or column to
  column"). There is no `REFERENCES` type; `DECLARED_JOINS_TO` is table to table. Glue ingestion created no
  join edges for the Tallgrass tables.
- **Direct modifications publish at once** under the Agent Context's default curation policy: 135 edits, 135
  change sets, all `PUBLISHED`. A context-state check afterwards shows the new `DIRECT_MODIFICATION` change
  sets and a moved `agent_context.updated_at`; nothing else moved.

**Bedrock managed knowledge bases (arm D's `Retrieve`)**

- `Retrieve` rejects `vectorSearchConfiguration` on a managed knowledge base.
  Use `managedSearchConfiguration` (`numberOfResults`; reranking is left at
  the service default).
- Sources come back as virtual-hosted HTTPS S3 URLs
  (`https://<bucket>.s3.<region>.amazonaws.com/<key>`), not `s3://` URIs.

**`RetrieveKnowledgeBase` through Claude Code's MCP client**

- It failed with `SerializationException - Unexpected field type`.
- The same call works from the Python MCP client.

**Agent SDK isolation**

- Set `setting_sources=[]`, `tools=[]` and `strict_mcp_config=True`, and run in an
  empty temp `cwd`.
- Without that, the agent can pick up the user's CLAUDE.md, MCP servers and
  built-in tools, which contaminates the comparison.
- Get the final answer through `output_format`, which returns it in
  `ResultMessage.structured_output`.

**Agent SDK turns and error results** (claude-agent-sdk 0.2.190, bundled CLI 2.1.337, found in #28)

- `max_turns` reaches the CLI as `--max-turns` and is enforced in model turns:
  one per assistant response, however many tool calls it makes.
- `ResultMessage.num_turns` counts something else: the prompt plus every tool
  result, and the structured-output call is one of them. With parallel tool
  calls it passes the cap. The first curation reported 221 against a cap of
  150, in about 104 model turns. To count model turns, count distinct
  `AssistantMessage.message_id`s where `parent_tool_use_id` is None. The SDK
  yields one AssistantMessage per content block, so counting messages
  overcounts.
- On an error result (`error_max_turns`, `error_max_budget_usd`, an API
  error) the SDK yields the `ResultMessage` and then raises `ResultError`,
  whose `data` is the same payload. Catch it inside the `async for`, or the
  cost, usage and tool calls seen so far are lost.

**Cost signals**

- `ResultMessage.total_cost_usd` and `usage` give model cost and tokens per run.
- Count AWS calls in your own tool wrappers, per run, not per session.

**Question design**

- Don't put the answer's key in the question. U4 originally said "chat 069 says
  order #W2417020 was cancelled", which let a SQL-only agent answer it without
  reading the chat.

**Data quirks in the tau-bench sample**

- Support chats are simulated sessions and were not applied to the data. Chat
  069 cancels an order that is still `pending` in the tables.
- Every cancelled order has a shipment row.
