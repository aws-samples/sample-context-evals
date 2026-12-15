# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""context-evals: build-set, run, grade, report.

Each command reads the previous step's files and writes its own:

  build-set  query log (JSONL)        -> <set>/questions.jsonl, held_out.jsonl, variants.jsonl,
             [+ tickets and chat (JSONL)]  build_log.jsonl, owner_review.csv
  review-export  <set>                -> <set>/owner_review.csv (the owner-review queue, for a data owner)
  review-import  edited CSV           -> <set>/questions.jsonl, held_out.jsonl, variants.jsonl updated
  review-queue   <set> + outcomes.jsonl -> questions most arms got wrong, drifted golds, and golds the matcher
                                         check found wrong, queued; owner_review.csv rewritten
  run        <set>/questions.jsonl    -> results/<run-id>/runs.jsonl, run_config.json, gold_drift.jsonl
             and variants.jsonl            (--final adds held_out.jsonl and records the run)
  grade      runs.jsonl + questions   -> results/<run-id>/outcomes.jsonl (--final for a final run)
  judge-sample  outcomes.jsonl        -> results/<run-id>/judge_review.csv (judged answers for people to grade)
  judge-import  graded CSV            -> results/<run-id>/judge_grades.jsonl, <set>/judge_validations.json
  matcher-sample  outcomes.jsonl      -> results/<run-id>/matcher_review.csv (SQL answers the result-set
                                         matcher rejected, for a data owner to grade; --final for a final run)
  matcher-import  graded CSV          -> results/<run-id>/matcher_grades.jsonl, <set>/matcher_validations.json
  report     runs + outcomes          -> results/<run-id>/report.txt, report.json (and stdout)
  economics  report.json + worksheet  -> results/<run-id>/economics.txt, economics.json, break_even.png
  import-history athena|redshift      -> a query log (JSONL) for build-set --log, from the customer's
                                         Athena or Redshift query history (read-only; own flags)
  export-context-eval  <set>          -> scenario JSON for AWS Context's built-in evaluation (--final: the
                                         held-out set); never starts an evaluation
  rule-probe  generator output        -> results/<run-id>/probes.jsonl, rule_probes.jsonl, rule_probe_summary.json:
                                         can the floor arm guess each synthetic business rule? (#3; own flags)
  pricing-run calls|derive            -> results/pricing/<id>/calls.jsonl, then rates.json: per-call AWS rates
                                         measured from the bill, for `run --aws-rates` (#27; own flags)
  context-state record|check          -> <run-dir>/context_state.json: the Agent Context's curated state, then
                                         a read-only check that it hasn't changed, for `run --context-state`
                                         (#28; own flags)
  oracle-review  <set> + generator output -> <set>/oracle_review.csv, owner_review_human.csv: synthetic
                                         benchmark only, an isolated oracle agent with the generator's answer
                                         key reviews the owner-review queue (#28 Q157; own flags)
  review-settle  <set> [+ english_check.csv] -> <set> questions settled, settle_summary.json: synthetic
                                         benchmark only, ends the gold review with no person; unresolved rows
                                         become contested, scored by `report` as a sensitivity range (#28 Q171)
  curate propose|plan|apply  edits file (YAML) -> an isolated agent proposes edits; plan resolves them against
                                         the Agent Context (read-only); apply sends CreateChangeSet and appends
                                         to <edits dir>/applied.jsonl (#28; own flags)

Every command takes the same backends flags:

  --sql duckdb:<seed.sql|db.duckdb> | athena:<workgroup>/<database>
        | execute-sql:<agent-context-id>/<database>   (AWS Context's ExecuteSql, for every arm)
  --llm replay:<cassette.jsonl> | record:<cassette.jsonl> | agent-sdk
  --catalog <catalog.json> | glue:<database>       arm B's knowledge source; also build-set's
                                                   question-writer fallback
  --documents <dir> [--documents-subset <file>]    arm C's knowledge source
  --knowledge-base <ID>                            arm D's knowledge source (Bedrock knowledge base)
  --metrics <metrics.yaml>                         arm E's knowledge source (the metrics YAML)
  --agent-context <ID>                             arms F and G's knowledge source (AWS Context)
  --profile <name> --region <region>               required by the AWS backends (Athena, Glue, the
                                                   knowledge base, AWS Context); never defaulted
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from context_evals.arms import AGENT_MODELS, ARMS, SPLIT_TRIALS, TRIALS, available_arms
from context_evals.backends import make_backends
from context_evals.builder import DEFAULT_SEED, WRITER_MODEL
from context_evals.checks import MAX_GOLD_ROWS, ROUND_TRIP_MODEL
from context_evals.grouping import GROUP_BATCH, GROUPER_MODEL
from context_evals.held_out import FILE as HELD_OUT_FILE, MAX_FRACTION as HELD_OUT_MAX_FRACTION, SIZE as HELD_OUT_SIZE
from context_evals.review import ARM_SHARE as REVIEW_ARM_SHARE, MIN_ARMS as REVIEW_MIN_ARMS
from context_evals.review import SAMPLE_FRACTION as REVIEW_FRACTION
from context_evals.judge import JUDGE_MODEL
from context_evals.judge_validation import SIZE as JUDGE_SAMPLE_SIZE
from context_evals.matcher_validation import SIZE as MATCHER_SAMPLE_SIZE
from context_evals.querylog import DEFAULT_SERVICE_ROLE_PATTERNS
from context_evals.router import ESCALATE_ON
from context_evals.variants import FILE as VARIANTS_FILE, FRACTION as VARIANT_FRACTION, PARAPHRASE_MODEL
from context_evals.variants import read as read_variants


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="context-evals", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sql", help="SQL engine: duckdb:<seed.sql|db.duckdb>, athena:<workgroup>/<database> or "
                                      "execute-sql:<agent-context-id>/<database>")
    common.add_argument("--llm", help="LLM: replay:<cassette>, record:<cassette> or agent-sdk")
    common.add_argument("--catalog",
                        help="arm B's data catalog: a catalog.json (the synthetic format) or glue:<database>")
    common.add_argument("--documents", type=Path, help="documents directory for arm C (.md and .txt, recursive)")
    common.add_argument("--documents-subset", type=Path,
                        help="file listing the person-picked documents arm C uses when they're over the token cap")
    common.add_argument("--knowledge-base", metavar="ID",
                        help="arm D's Bedrock knowledge base ID; with --documents it must hold the same documents")
    common.add_argument("--metrics", type=Path,
                        help="arm E's metrics YAML (the generator's metrics/metrics.yaml), served through "
                             "list_metrics and get_metric")
    common.add_argument("--agent-context", metavar="ID",
                        help="arms F and G's knowledge source: an AWS Context Agent Context ID")
    common.add_argument("--profile", help="AWS named profile for the AWS backends (required by them; no default)")
    common.add_argument("--region", help="AWS Region for the AWS backends (required by them; no default)")

    b = sub.add_parser("build-set", parents=[common], help="build an eval set from a query log")
    b.add_argument("--log", required=True, type=Path, help="query history in the JSONL import format")
    b.add_argument("--out", required=True, type=Path, help="eval-set directory to write")
    b.add_argument("--writer-model", default=WRITER_MODEL, help="model that writes the questions")
    b.add_argument("--grouper", choices=["llm", "none"], default="llm",
                   help="how each question gets its primary group; none puts every question in one stratum")
    b.add_argument("--grouper-model", default=GROUPER_MODEL, help="model that assigns primary groups")
    b.add_argument("--group-batch-size", type=int, default=GROUP_BATCH,
                   help="query fingerprints per grouper call (default: %(default)s)")
    b.add_argument("--round-trip-model", default=ROUND_TRIP_MODEL,
                   help="pinned model for the round-trip check, from another family than the question writer's "
                   "(default: %(default)s)")
    b.add_argument("--max-gold-rows", type=int, default=MAX_GOLD_ROWS,
                   help="gold results with more rows are trivially large and excluded (default: %(default)s)")
    b.add_argument("--size", type=int, default=None,
                   help="questions to draw, stratified by primary group; default: every fingerprint")
    b.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling seed (also picks the variants)")
    b.add_argument("--variant-fraction", type=float, default=VARIANT_FRACTION,
                   help="share of the main set that gets a paraphrase and a typo variant, rounded down; 0 for "
                   "none (default: %(default)s)")
    b.add_argument("--paraphrase-model", default=PARAPHRASE_MODEL,
                   help="model that writes the paraphrase variants (default: %(default)s)")
    b.add_argument("--tickets", type=Path, default=None,
                   help="tickets and chat in the JSONL import format (see context_evals.tickets): answered records "
                   "become text questions, declined and clarification-requested ones mined negatives")
    b.add_argument("--perturbed", type=int, default=None,
                   help="perturbed negatives to make from the answerable SQL questions, split between a removed "
                   "constraint (expects clarification) and a missing attribute (expects a decline); every one is "
                   "queued for owner review (default: 10%% of the drawn SQL questions, rounded down)")
    b.add_argument("--held-out", type=int, default=HELD_OUT_SIZE, dest="held_out",
                   help="questions to split off into the held-out set, stratified by primary group and seeded; at "
                   "most --held-out-max-fraction of the set (default: %(default)s)")
    b.add_argument("--held-out-max-fraction", type=float, default=HELD_OUT_MAX_FRACTION,
                   help="the held-out set's largest share of the questions, rounded down (default: %(default)s)")
    b.add_argument("--review-fraction", type=float, default=REVIEW_FRACTION,
                   help="share of each primary group of the main set queued for owner review, rounded up "
                   "(default: %(default)s)")
    b.add_argument("--overwrite-reviewed", action="store_true",
                   help="rebuild even though --out holds imported owner edits, which are lost; import the edited "
                   "CSVs again afterwards (saved in <set>/owner_review_imports/)")
    b.add_argument("--service-role-pattern", action="append", dest="service_role_patterns", default=None,
                   metavar="GLOB", help="user glob that marks machine traffic (repeatable; replaces the defaults: "
                   + ", ".join(DEFAULT_SERVICE_ROLE_PATTERNS) + ")")

    r = sub.add_parser("run", parents=[common], help="run arms on an eval set")
    r.add_argument("--set", required=True, type=Path, dest="set_dir")
    r.add_argument("--run-id", default=None, help="results/<run-id>; defaults to a timestamp")
    r.add_argument("--results", type=Path, default=Path("results"), help="results root (git-ignored)")
    r.add_argument("--arms", nargs="+", default=None, choices=list(ARMS),
                   help="arms to run (default: the floor arm and every arm whose knowledge source is given)")
    r.add_argument("--models", "--model", nargs="+", default=list(AGENT_MODELS), dest="models",
                   help="agent models; every arm runs on each one (default: %(default)s)")
    r.add_argument("--trials", type=int, default=TRIALS, help="trials per question, arm and model")
    r.add_argument("--split-trials", type=int, default=SPLIT_TRIALS,
                   help="total trials for a question and model where the arms split (default: %(default)s)")
    r.add_argument("--retry-failures", action="store_true",
                   help="on resume, rerun cells whose record is a run failure (errored or timed out)")
    r.add_argument("--aws-rates", type=Path, default=None, metavar="RATES_JSON",
                   help="price AWS calls at a pricing run's measured rates (results/pricing/<id>/rates.json, from "
                        "`pricing-run derive`), falling back to the estimates for APIs it didn't measure; default: "
                        "the estimates in pricing.py")
    r.add_argument("--context-state", type=Path, default=None, metavar="CONTEXT_STATE_JSON",
                   help="the Agent Context's curated state (from `context-state record`): refuse to start or "
                        "resume arms F and G if the live state differs, check again at the end, and record its "
                        "state_sha256 in run_config.json (#28)")
    r.add_argument("--concurrency", type=int, default=1, metavar="N",
                   help="cells to run at once, each its own isolated agent (Q173). Not an eval setting: a resume may "
                        "change it. Latency rises with it (Athena queues queries), so compare latency only between "
                        "runs at the same concurrency (default: %(default)s, one at a time)")
    r.add_argument("--budget-usd", type=float, default=None, metavar="USD",
                   help="hard stop: once the model plus AWS cost recorded in the run (earlier invocations included) "
                        "reaches USD, start no new cells, record the ones in flight and exit non-zero; resume with a "
                        "higher budget to continue (default: no budget)")
    _final_arg(r)
    _judge_args(r)

    for name, help_ in [("grade", "grade a run"), ("report", "report on a graded run")]:
        c = sub.add_parser(name, parents=[common], help=help_)
        c.add_argument("--set", required=True, type=Path, dest="set_dir")
        c.add_argument("--run", required=True, type=Path, dest="run_dir")
        if name == "grade":
            _final_arg(c)
            _judge_args(c)
        else:
            c.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: %(default)s)")
            c.add_argument("--resamples", type=int, default=2000,
                           help="bootstrap resamples (default: %(default)s)")
            c.add_argument("--router", nargs=2, action="append", default=[], metavar=("CHEAP", "EXPENSIVE"),
                           help="simulate arm H: CHEAP's answer, escalated to EXPENSIVE when CHEAP reports "
                                "needs_clarification or cannot_answer (repeatable)")
            c.add_argument("--router-escalate", nargs="+", default=list(ESCALATE_ON), choices=list(ESCALATE_ON),
                           metavar="STATUS",
                           help="the cheap arm's answer statuses that escalate, for every --router; one or more "
                                "of %(choices)s (default: both)")
            c.add_argument("--curation", type=Path, default=None, metavar="DIR",
                           help="the curation directory (propose_summary.json, applied.jsonl, optionally "
                                "context_state.json): disclose how the Agent Context was curated when arm F or G "
                                "ran, and carry its cost into report.json for `economics` (#28)")
            c.add_argument("--hours", type=Path, default=None,
                           help="the curation-hours log (CSV): its arm=context, phase=setup rows are the human "
                                "review of the curation, for the disclosure")
            drifted = c.add_mutually_exclusive_group()
            drifted.add_argument("--exclude-drifted", action="store_true", default=None,
                                 help="leave out of every table the questions whose gold drifted during the run "
                                      "(gold_drift.jsonl); the default for a run not pinned to a snapshot")
            drifted.add_argument("--keep-drifted", action="store_false", dest="exclude_drifted",
                                 help="keep them, graded against the frozen gold and flagged in the disclosures; "
                                      "the default for a pinned run")

    x = sub.add_parser("review-export", help="write the owner-review queue as a CSV for a data owner to edit")
    x.add_argument("--set", required=True, type=Path, dest="set_dir")
    x.add_argument("--out", type=Path, default=None, help="CSV to write (default: <set>/owner_review.csv)")
    q = sub.add_parser("review-queue", help="queue for owner review every question most arms got wrong in a "
                                            "graded run (reason disagreement), every question whose gold "
                                            "drifted during it (reason drift) and every question its matcher "
                                            "check found with wrong gold (reason matcher_gold), then rewrite "
                                            "owner_review.csv")
    q.add_argument("--set", required=True, type=Path, dest="set_dir")
    q.add_argument("--run", required=True, type=Path, dest="run_dir", help="a graded run (its outcomes.jsonl)")
    q.add_argument("--arm-share", type=float, default=REVIEW_ARM_SHARE,
                   help="queue a question when more than this share of the arms that answered it got it wrong, "
                   "each arm's outcomes averaged over trials and models, run failures left out (default: "
                   "%(default)s, a strict majority)")
    q.add_argument("--min-arms", type=int, default=REVIEW_MIN_ARMS,
                   help="arms that must have answered a question for it to be queued (default: %(default)s)")
    _final_arg(q)
    i = sub.add_parser("review-import", parents=[common],
                       help="apply a data owner's edited review CSV to the eval set (--sql to re-freeze edited SQL)")
    i.add_argument("--set", required=True, type=Path, dest="set_dir")
    i.add_argument("--file", required=True, type=Path, help="the edited owner-review CSV")
    i.add_argument("--reviewer", default=None, help="who reviewed, for rows whose reviewer column is blank")
    i.add_argument("--by", choices=["owner", "oracle", "agreed", "tiebreak"], default="owner",
                   help="who decided: owner (a person, the default), oracle (an oracle-review file, synthetic "
                        "benchmark only, #28 Q157), agreed (a second-opinion file: the oracle and an independent "
                        "second reviewer agreed, Q163) or tiebreak (a tie-break file: a third blind reviewer "
                        "sided with one of them, Q170); a person's decision always wins")

    js = sub.add_parser("judge-sample", help="draw a seeded sample of a graded run's judged answers, stratified by "
                                             "arm and judge outcome plus every self-contradicting judgement, as a "
                                             "CSV for people to grade")
    js.add_argument("--set", required=True, type=Path, dest="set_dir")
    js.add_argument("--run", required=True, type=Path, dest="run_dir", help="a graded run (its outcomes.jsonl)")
    js.add_argument("--size", type=int, default=JUDGE_SAMPLE_SIZE,
                    help="answers in the stratified part, before the self-contradicting ones (default: %(default)s)")
    js.add_argument("--seed", type=int, default=0, help="sampling seed (default: %(default)s)")
    js.add_argument("--blind", action="store_true",
                    help="leave the judge's ratings, reason and outcome out of the CSV, so graders aren't anchored")
    js.add_argument("--redraw", action="store_true",
                    help="draw again even though grades of another draw were imported; discards them")
    js.add_argument("--out", type=Path, default=None, help="CSV to write (default: <run>/judge_review.csv)")
    ji = sub.add_parser("judge-import", help="apply people's grades from a judge-review CSV and record the "
                                             "judge-human agreement in the eval set's ledger")
    ji.add_argument("--set", required=True, type=Path, dest="set_dir")
    ji.add_argument("--run", required=True, type=Path, dest="run_dir")
    ji.add_argument("--file", required=True, type=Path, help="the graded judge-review CSV")
    ji.add_argument("--grader", default=None, help="who graded, for rows whose grader column is blank")

    ms = sub.add_parser("matcher-sample", help="draw a seeded sample, stratified by arm, of the SQL answers the "
                                               "result-set matcher graded confident_error, as a CSV for a data "
                                               "owner to grade acceptable or not")
    ms.add_argument("--set", required=True, type=Path, dest="set_dir")
    ms.add_argument("--run", required=True, type=Path, dest="run_dir", help="a graded run (its outcomes.jsonl)")
    ms.add_argument("--size", type=int, default=MATCHER_SAMPLE_SIZE,
                    help="rejected answers to draw, split equally across arms (default: %(default)s)")
    ms.add_argument("--seed", type=int, default=0, help="sampling seed (default: %(default)s)")
    ms.add_argument("--redraw", action="store_true",
                    help="draw again even though grades of another draw were imported; discards them")
    ms.add_argument("--out", type=Path, default=None, help="CSV to write (default: <run>/matcher_review.csv)")
    _final_arg(ms)
    mi = sub.add_parser("matcher-import", help="apply a data owner's grades from a matcher-review CSV and record "
                                               "the result-set matcher's false-negative rate in the eval set's "
                                               "ledger")
    mi.add_argument("--set", required=True, type=Path, dest="set_dir")
    mi.add_argument("--run", required=True, type=Path, dest="run_dir")
    mi.add_argument("--file", required=True, type=Path, help="the graded matcher-review CSV")
    mi.add_argument("--grader", default=None, help="who graded, for rows whose grader column is blank")

    e = sub.add_parser("economics", help="TCO, break-even chart and recommendation from a report and the "
                                         "customer's worksheet")
    e.add_argument("--run", type=Path, dest="run_dir", help="run directory holding report.json (from `report`)")
    e.add_argument("--worksheet", type=Path, help="the customer's economics worksheet (YAML)")
    e.add_argument("--hours", type=Path, default=None, help="the curation-hours log (CSV)")
    e.add_argument("--results", choices=["main", "held_out"], default="main",
                   help="which results in report.json to price (default: %(default)s)")
    e.add_argument("--include-synthetic-hours", action="store_true",
                   help="count synthetic-benchmark curation hours (marks the output not customer-facing)")
    e.add_argument("--curation", type=Path, default=None, metavar="DIR",
                   help="the curation directory, whose curator-agent cost goes into arms F and G's setup "
                        "(default: the record report.json carries from `report --curation`)")
    e.add_argument("--write-templates", type=Path, metavar="DIR",
                   help="write the worksheet and curation-hours templates to DIR and stop")

    from context_evals import history

    history.add_parser(sub)
    from context_evals import context_export

    context_export.add_parser(sub)
    from context_evals.synthetic import rule_probes

    rule_probes.add_parser(sub)
    from context_evals import pricing_run

    pricing_run.add_parser(sub)
    from context_evals import context_state

    context_state.add_parser(sub)
    from context_evals import curate

    curate.add_parser(sub)
    from context_evals import oracle_review

    oracle_review.add_parser(sub)
    st = sub.add_parser("review-settle",
                        help="synthetic benchmark only: end the gold review with no person (#28, Q171). Rows the "
                             "reviewers couldn't settle become contested, with their candidate golds; samples keep "
                             "their automated decisions; the English check drops or keeps paraphrases and leaks")
    st.add_argument("--set", required=True, type=Path, dest="set_dir")
    st.add_argument("--sql", required=True, help="the SQL engine the set's gold was frozen on (candidate golds and "
                                                 "a sampled second-reviewer gold are frozen again)")
    st.add_argument("--english", type=Path, default=None,
                    help="the English check a person filled (default: <set>/english_check.csv): same/different for "
                         "a requeued paraphrase, leaks/ok for a leak-check flag; a blank decision drops the row")
    st.add_argument("--profile", help="AWS named profile (Athena); no default")
    st.add_argument("--region", help="AWS Region; no default")
    return p


def _final_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--final", action="store_true",
                   help=f"the final run: include the held-out set ({HELD_OUT_FILE}), which is refused without it")


def _judge_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--judge-model", default=JUDGE_MODEL,
                   help="pinned text-answer judge model; must differ in family from the agent model")
    p.add_argument("--judge-cache", type=Path, default=Path("results") / "judge_cache.jsonl",
                   help="judge outcome cache, shared across runs (git-ignored)")


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "import-history":
        from context_evals import history

        print(history.describe(history.main(args)))
        return
    if args.command == "rule-probe":
        from context_evals.synthetic import rule_probes

        rule_probes.main(args)
        return
    if args.command == "pricing-run":
        from context_evals import pricing_run

        pricing_run.main(args)
        return
    if args.command == "context-state":
        from context_evals import context_state

        context_state.main(args)
        return
    if args.command == "oracle-review":
        from context_evals import oracle_review

        oracle_review.main(args)
        return
    if args.command == "review-settle":
        from context_evals import settle

        settle.main(args)
        return
    if args.command == "curate":
        from context_evals import curate

        curate.main(args)
        return
    if args.command == "export-context-eval":
        from context_evals import context_export

        context_export.main(args)
        return
    if args.command == "economics":
        from context_evals import economics

        if args.write_templates:
            for path in economics.write_templates(args.write_templates).values():
                print(f"wrote {path}")
        elif not (args.run_dir and args.worksheet):
            parser.error("economics needs --run and --worksheet (or --write-templates DIR)")
        else:
            print(economics.run(args.run_dir, args.worksheet, args.hours, results=args.results,
                                include_synthetic_hours=args.include_synthetic_hours, curation=args.curation))
        return
    if args.command == "review-export":
        from context_evals.review import export

        print(f"wrote {export(args.set_dir, args.out)}")
        return
    if args.command == "review-queue":
        from context_evals.review import FILE as REVIEW_FILE, queue_disagreements

        done = queue_disagreements(args.set_dir, args.run_dir, final=args.final, arm_share=args.arm_share,
                                   min_arms=args.min_arms)
        held = f" ({done['held_out_queued']} held out)" if done["final"] else ""
        flagged = sum(len(done[k]) for k in ("flagged_verified", "drift_flagged_verified",
                                             "matcher_gold_flagged_verified"))
        print(f"{len(done['queued'])} questions most arms got wrong, {len(done['drift_queued'])} whose gold "
              f"drifted and {len(done['matcher_gold_queued'])} the matcher check found with wrong gold are "
              f"queued{held}, {len(done['newly_queued'])} of them new; {flagged} already owner-verified, flagged "
              f"and left as decided; {args.set_dir / REVIEW_FILE} rewritten")
        return
    if args.command == "judge-sample":
        from context_evals.judge_validation import sample

        done = sample(args.set_dir, args.run_dir, size=args.size, seed=args.seed, blind=args.blind,
                      redraw=args.redraw, out=args.out)
        print(f"wrote {done['file']}: {done['rows']} judged answers, {done['stratified']} drawn from "
              f"{done['strata']} (arm, outcome) strata and {done['self_contradiction']} self-contradicting "
              f"judgements, {done['graded']} already graded; judge {done['judge_model']} version "
              f"{done['judge_version']}")
        return
    if args.command == "judge-import":
        from context_evals.judge_validation import import_

        done = import_(args.set_dir, args.run_dir, args.file, grader=args.grader)
        rate = done["outcome"]["rate"]
        print(f"imported {done['imported']} grades from {args.file}; {done['graded']} graded in all, outcome "
              f"agreement {'n/a' if rate is None else f'{100 * rate:.1f}%'} on {done['stratified_graded']} "
              f"stratified answers; recorded in {args.set_dir / 'judge_validations.json'}")
        return
    if args.command == "matcher-sample":
        from context_evals.matcher_validation import sample as matcher_sample

        done = matcher_sample(args.set_dir, args.run_dir, size=args.size, seed=args.seed, final=args.final,
                              redraw=args.redraw, out=args.out)
        held = f" ({done['held_out']} held out)" if args.final else ""
        print(f"wrote {done['file']}: {done['rows']} of the {done['rejected']} SQL answers the result-set matcher "
              f"rejected, drawn from {done['arms']} arms{held}, {done['graded']} already graded; matcher version "
              f"{done['matcher_version']}")
        return
    if args.command == "matcher-import":
        from context_evals.matcher_validation import LEDGER as MATCHER_LEDGER, import_ as matcher_import

        done = matcher_import(args.set_dir, args.run_dir, args.file, grader=args.grader)
        fnr = done["false_negative_rate"]["rate"]
        print(f"imported {done['imported']} grades from {args.file}; {done['graded']} graded in all, matcher "
              f"false-negative rate {'n/a' if fnr is None else f'{100 * fnr:.1f}%'}; recorded in "
              f"{args.set_dir / MATCHER_LEDGER}")
        if done["causes"].get("gold"):
            final = " --final" if done["final"] else ""
            print(f"{done['causes']['gold']} acceptable answers have cause gold; queue their questions for owner "
                  f"review with `review-queue --set {args.set_dir} --run {args.run_dir}{final}`")
        return
    knowledge = {k: getattr(args, k) for k in ("catalog", "documents", "documents_subset", "knowledge_base",
                                                "metrics", "profile", "region") if getattr(args, k)}
    if args.agent_context:
        knowledge["agent_context"] = args.agent_context
    backends = make_backends(args.sql, args.llm, **knowledge)

    if args.command == "build-set":
        from context_evals.builder import build_set
        from context_evals.grouping import LlmGrouper, no_grouping

        grouper = (LlmGrouper(backends.require_llm(), args.grouper_model, args.group_batch_size)
                   if args.grouper == "llm" else no_grouping)
        qs = build_set(args.log, args.out, backends, writer_model=args.writer_model, size=args.size, seed=args.seed,
                       service_role_patterns=args.service_role_patterns or DEFAULT_SERVICE_ROLE_PATTERNS,
                       grouper=grouper, round_trip_model=args.round_trip_model, max_gold_rows=args.max_gold_rows,
                       tickets_path=args.tickets, perturbed=args.perturbed,
                       variant_fraction=args.variant_fraction, paraphrase_model=args.paraphrase_model,
                       held_out_size=args.held_out, held_out_max_fraction=args.held_out_max_fraction,
                       review_fraction=args.review_fraction, overwrite_reviewed=args.overwrite_reviewed)
        held = json.loads((args.out / "build_config.json").read_text())["held_out"]
        print(f"wrote {len(qs)} questions to {args.out / 'questions.jsonl'}, {held['n']} held out to "
              f"{args.out / HELD_OUT_FILE} (sha256 {held['sha256'][:12]}) and "
              f"{len(read_variants(args.out))} variants to {args.out / VARIANTS_FILE}; owner review queue in "
              f"{args.out / 'owner_review.csv'}")
    elif args.command == "review-import":
        from context_evals.review import export, import_

        done = import_(args.set_dir, args.file, backends.sql, reviewer=args.reviewer, by=args.by)
        skipped = (f", {len(done['skipped_owner_decided'])} skipped because a person already decided them"
                   if done["skipped_owner_decided"] else "")
        print(f"imported {args.file} (decided by {args.by}): {len(done['verified'])} verified, "
              f"{len(done['rejected'])} rejected, {len(done['edited'])} edited, {len(done['variants_followed'])} "
              f"variants followed their source, {len(done['variants_dropped'])} dropped{skipped}; "
              f"{export(args.set_dir)} rewritten")
    elif args.command == "run":
        from context_evals.context_state import load as load_state
        from context_evals.pricing import load_rates
        from context_evals.runner import run

        out = args.results / (args.run_id or time.strftime("%Y%m%d-%H%M%S"))
        recs = run(args.set_dir, out, backends, args.arms or available_arms(backends), args.models,
                   trials=args.trials,
                   split_trials=args.split_trials, judge_model=args.judge_model, judge_cache=args.judge_cache,
                   retry_failures=args.retry_failures, final=args.final,
                   aws_rates=load_rates(args.aws_rates) if args.aws_rates else None,
                   context_state=load_state(args.context_state) if args.context_state else None,
                   concurrency=args.concurrency, budget_usd=args.budget_usd)
        print(f"{len(recs)} runs in {out / 'runs.jsonl'}; grade them with `grade --run {out}`")
    elif args.command == "grade":
        from context_evals.grading import grade

        graded = grade(args.set_dir, args.run_dir, backends, args.judge_model, args.judge_cache, final=args.final)
        print(f"graded {len(graded)} runs -> {args.run_dir / 'outcomes.jsonl'}")
    elif args.command == "report":
        from context_evals.report import report

        print(report(args.set_dir, args.run_dir, backends, seed=args.seed, resamples=args.resamples,
                     routers=[tuple(r) for r in args.router], escalate_on=tuple(args.router_escalate),
                     exclude_drifted=args.exclude_drifted, curation=args.curation, hours=args.hours))


if __name__ == "__main__":
    main()
