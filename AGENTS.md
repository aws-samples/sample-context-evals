# AGENTS.md

This repo is for building a decision-grade eval: whether AWS Context pays for
itself for a customer's query agents. The harness is a `uv` CLI in
`src/context_evals/` (`build-set`, `run`, `grade`, `report`); only the floor arm
exists so far. `README.md` says how to run it offline against the fixture.
Run `uv run pytest` after any change.

## Read before working

- `docs/eval-design.md`: the plan. Read it before designing arms, questions,
  metrics or the cost model. Record any departure from it in that doc.
- `docs/prototype-notes.md`: Context's built-in evaluation, pricing, and
  `ExecuteSql` / Agent SDK gotchas. Read it before you call AWS Context or
  write agent code.

## Eval invariants

These are what make the comparison fair. Breaking one invalidates the results.

- **Only the knowledge source varies between arms,** including how it is
  retrieved. Model, base prompt, SQL tool, turn budget and timeout stay the same.
  Arms aren't cumulative: each is the floor arm plus one knowledge source. Use the
  terms in `GLOSSARY.md`.
- **Agents run isolated:** empty temp `cwd`, `setting_sources=[]`, `tools=[]`,
  `strict_mcp_config=True`. No CLAUDE.md, user MCP servers or built-in tools
  reach the agent under test.
- **Questions come from real demand** (logs, tickets, traces) or from people
  who didn't build the context. Write questions without consulting the Context
  contents.
- **The held-out set stays untouched until reporting.**
- **Gold answers are frozen results.** Every question passes the automatic
  checks; a data owner verifies a sample, the disputed questions and the whole
  held-out set. Each question records its verification status. SQL answers are
  compared by result set, not SQL text. On the synthetic benchmark only, the
  oracle agent (with the generator's answer key) and the blind second and third
  reviewers do that review, and rows they can't settle are scored as a
  sensitivity range (`oracle-review`, `review-settle`, Q157–Q171); customer
  pilots still need real data owners.
- **Every result carries cost per correct answer,** alongside accuracy.

## Working conventions

- **Python:** use `uv` for environments and dependencies. Quote YAML strings
  that contain `#`.
- **AWS:** ask the user which profile and Region to use. Prefer read-only calls.
  Change sets, curation proposals, `PutTrace` and `StartEvaluation` change state
  or spend money, so run them only when the user asks.
- **Infrastructure** goes in one AWS CDK app. The user deploys it.
- **Committed files hold no account IDs, ARNs with account IDs, or customer
  data.** Run results go in a git-ignored `results/` directory.

## Agent skills

### Issue tracker

The project's issue tracker. Issue numbers (`#28`) and decision numbers
(`Q172`) in the docs refer to the project's history.

### Triage labels

The five default labels: needs-triage, needs-info, ready-for-agent,
ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See
`docs/agents/domain.md`.
