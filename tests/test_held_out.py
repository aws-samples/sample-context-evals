# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The held-out set and owner review (#11): build-set splits off a stratified, seeded held-out set into its own
file with its hash; run and grade refuse it without --final; report prints the hash and whether it ran before.
The owner-review queue holds a sample of each primary group, every perturbed question and the whole held-out
set, and importing a data owner's edited CSV updates the eval set."""

import csv
import hashlib
import json

import pytest

from context_evals import held_out, review, variants
from context_evals.backends import Backends, make_backends
from context_evals.builder import build_set
from context_evals.cli import main
from context_evals.files import read_jsonl
from context_evals.llm import ReplayLLM
from context_evals.runner import run

from conftest import FIXTURE
from test_variants import setup as variant_setup


def q(i, group="join", **kw):
    return {"id": f"{group}-{i}", "text": f"question {i}", "expected_behavior": "answer", "primary_group": group,
            "negative": None, **kw}


# --- the split -----------------------------------------------------------------------------------------------

def test_the_split_is_stratified_by_group_seeded_and_does_not_depend_on_set_order():
    qs = [q(i, "join") for i in range(150)] + [q(i, "single-table") for i in range(75)] + \
         [q(i, "documents", gold={"kind": "text"}) for i in range(25)]
    main_, held, config = held_out.split(qs, 50, seed=0)
    assert len(held) == 50 and len(main_) == 200
    assert config["by_group"] == {"documents": 5, "join": 30, "single-table": 15}  # proportional
    assert all(h["held_out"] for h in held) and not any(m.get("held_out") for m in main_)
    again = held_out.split(list(reversed(qs)), 50, seed=0)[1]
    assert {h["id"] for h in again} == {h["id"] for h in held}
    assert {h["id"] for h in held_out.split(qs, 50, seed=1)[1]} != {h["id"] for h in held}


def test_a_small_set_keeps_most_of_its_questions_for_tuning():
    assert held_out.split([q(i) for i in range(10)], 50)[2]["n"] == 2  # at most 20%
    assert held_out.split([q(i) for i in range(4)], 50)[2]["n"] == 0


def test_a_perturbed_negative_goes_with_its_base():
    qs = [q(i) for i in range(20)]
    qs += [q(i, "ambiguous", expected_behavior="clarify",
             negative={"origin": "perturbed", "base_id": f"join-{i}"}) for i in range(20)]
    main_, held, config = held_out.split(qs, 50)
    bases = {h["id"] for h in held if not h["negative"]}
    assert len(bases) == 4  # 20% of the 20 non-perturbed questions; perturbed ones aren't in the pool
    assert {h["negative"]["base_id"] for h in held if h["negative"]} == bases
    assert config["perturbed_with_base"] == 4
    assert not any((m["negative"] or {}).get("base_id") in bases for m in main_)


def build(tmp_path, name="set", **kw):
    log, llm, backends = variant_setup(tmp_path, **{k: kw.pop(k) for k in ("round_trips",) if k in kw})
    out = tmp_path / name
    qs = build_set(log, out, backends, **{"held_out_size": 50, "variant_fraction": 0.2, "review_fraction": 0.2, **kw})
    return out, qs, backends


def test_build_set_writes_the_held_out_file_and_its_hash_and_is_stable_on_rerun(tmp_path, no_aws):
    out, qs, _ = build(tmp_path)
    config = json.loads((out / "build_config.json").read_text())
    held = read_jsonl(out / "held_out.jsonl")
    assert len(held) == 2 and len(qs) == 8
    assert config["held_out"]["file"] == "held_out.jsonl" and config["held_out"]["n"] == 2
    assert config["held_out"]["sha256"] == hashlib.sha256((out / "held_out.jsonl").read_bytes()).hexdigest()
    assert all(h["held_out"] for h in held)
    assert not {h["id"] for h in held} & {x["id"] for x in read_jsonl(out / "questions.jsonl")}
    # The split comes before the variants: no held-out question has one.
    assert not {h["id"] for h in held} & {v["variant_of"] for v in variants.read(out)}
    # The same questions are held out on a rerun. (The bytes, and so the hash, can differ when the engine returns
    # an unordered gold result in another row order, as DuckDB does for GROUP BY.)
    again, _, _ = build(tmp_path, "again")
    assert [h["id"] for h in read_jsonl(again / "held_out.jsonl")] == [h["id"] for h in held]
    assert [h["text"] for h in read_jsonl(again / "held_out.jsonl")] == [h["text"] for h in held]


# --- run, grade and report -----------------------------------------------------------------------------------

@pytest.fixture
def fixture_set(tmp_path):
    """The placeholder fixture's three questions, one of them held out."""
    backends = make_backends(f"duckdb:{FIXTURE / 'seed.sql'}", f"replay:{FIXTURE / 'cassette.jsonl'}")
    out = tmp_path / "set"
    build_set(FIXTURE / "query_log.jsonl", out, backends, held_out_size=1, held_out_max_fraction=0.5)
    return out, backends


def go(set_dir, run_dir, backends, final=False):
    return run(set_dir, run_dir, backends, ["floor"], ["opus"], trials=1, split_trials=1, final=final)


def test_run_and_grade_refuse_the_held_out_set_without_final(tmp_path, no_aws, fixture_set):
    from context_evals.grading import grade

    set_dir, backends = fixture_set
    [held] = read_jsonl(set_dir / "held_out.jsonl")
    # An ordinary run leaves the held-out set out.
    recs = go(set_dir, tmp_path / "plain", backends)
    assert held["id"] not in {r["question_id"] for r in recs} and len(recs) == 2
    assert json.loads((tmp_path / "plain" / "run_config.json").read_text())["final"] is False
    assert not (set_dir / held_out.LEDGER).exists()

    # A final run includes it, and grade refuses that run without --final.
    recs = go(set_dir, tmp_path / "final", backends, final=True)
    assert held["id"] in {r["question_id"] for r in recs} and len(recs) == 3
    with pytest.raises(SystemExit, match="final run"):
        grade(set_dir, tmp_path / "final", backends)
    assert {o["question_id"] for o in grade(set_dir, tmp_path / "final", backends, final=True)} >= {held["id"]}
    # Resuming a final run without --final, or a plain one with it, is refused.
    with pytest.raises(SystemExit, match="is a final run"):
        go(set_dir, tmp_path / "final", backends)
    with pytest.raises(SystemExit, match="is not a final run"):
        go(set_dir, tmp_path / "plain", backends, final=True)

    # A held-out question copied into the main set is refused too, by run and by grade.
    with (set_dir / "questions.jsonl").open("a") as f:
        f.write(json.dumps(held) + "\n")
    with pytest.raises(SystemExit, match="held out"):
        go(set_dir, tmp_path / "sneaky", backends)
    with pytest.raises(SystemExit, match="held-out"):
        main(["grade", "--set", str(set_dir), "--run", str(tmp_path / "final"), "--sql",
              f"duckdb:{FIXTURE / 'seed.sql'}", "--llm", f"replay:{FIXTURE / 'cassette.jsonl'}"])


def test_the_cli_takes_final_on_run_and_grade(tmp_path, no_aws, fixture_set, fixture_backends, monkeypatch):
    set_dir, _ = fixture_set
    monkeypatch.chdir(tmp_path)
    main(["run", "--set", str(set_dir), "--run-id", "f", "--models", "opus", "--trials", "1", "--split-trials", "1",
          "--final", *fixture_backends])
    main(["grade", "--set", str(set_dir), "--run", "results/f", "--final", *fixture_backends])
    assert len(read_jsonl(tmp_path / "results" / "f" / "outcomes.jsonl")) == 3


def test_report_prints_the_held_out_hash_and_whether_it_ran_before(tmp_path, no_aws, fixture_set, capsys):
    from context_evals.grading import grade
    from context_evals.report import report

    set_dir, backends = fixture_set
    sha = json.loads((set_dir / "build_config.json").read_text())["held_out"]["sha256"]
    for name in ("first", "second"):
        go(set_dir, tmp_path / name, backends, final=True)
        grade(set_dir, tmp_path / name, backends, final=True)
    go(set_dir, tmp_path / "second", backends, final=True)  # a resume isn't another run
    assert [e["run"] for e in read_jsonl(set_dir / held_out.LEDGER)] == [str(tmp_path / "first"),
                                                                        str(tmp_path / "second")]
    first = report(set_dir, tmp_path / "first", backends)
    assert f"sha256 {sha} (matches held_out.jsonl)" in first
    assert "final run: yes" in first and "Held-out set results" in first
    assert f"run before: yes ({tmp_path / 'second'})" in first  # every other final run
    plain = tmp_path / "plain"
    go(set_dir, plain, backends)
    grade(set_dir, plain, backends)
    out = report(set_dir, plain, backends)
    assert "final run: no" in out and "0 held-out questions in this run" in out


def test_report_says_the_held_out_set_has_not_run_before(tmp_path, no_aws, fixture_set):
    from context_evals.grading import grade
    from context_evals.report import report

    set_dir, backends = fixture_set
    go(set_dir, tmp_path / "only", backends, final=True)
    grade(set_dir, tmp_path / "only", backends, final=True)
    assert "run before: no" in report(set_dir, tmp_path / "only", backends)


# --- the owner-review queue ----------------------------------------------------------------------------------

def test_the_queue_has_a_fifth_of_each_group_every_perturbed_question_and_the_whole_held_out_set():
    qs = [q(i, "join") for i in range(10)] + [q(i, "single-table") for i in range(3)]
    picked = review.sample(qs, seed=0)
    assert sum(p.startswith("join") for p in picked) == 2 and sum(p.startswith("single") for p in picked) == 1
    assert set(review.sample(list(reversed(qs)), seed=0)) == set(picked)  # set order doesn't matter
    merged = review.merge([{"id": "a", "reasons": ["perturbed"]}],
                          [{"id": "a", "reasons": ["sample"]}, {"id": "a", "reasons": ["sample"]},
                           {"id": "b", "reasons": ["held_out"]}])
    assert merged == [{"id": "a", "reasons": ["perturbed", "sample"]}, {"id": "b", "reasons": ["held_out"]}]


def test_build_set_queues_the_sample_and_the_held_out_set_and_writes_the_csv(tmp_path, no_aws):
    out, qs, _ = build(tmp_path)
    config = json.loads((out / "build_config.json").read_text())
    queue = {e["id"]: e["reasons"] for e in config["owner_review_queue"]}
    assert len(queue) == len(config["owner_review_queue"])  # nobody twice
    held = read_jsonl(out / "held_out.jsonl")
    assert all("held_out" in queue[h["id"]] for h in held)
    sampled = [i for i, r in queue.items() if "sample" in r]
    assert len(sampled) == 2 and set(sampled) <= {x["id"] for x in qs}  # ceil(20% of 8), main set only
    for x in [*qs, *held]:
        assert x["owner_review"]["reasons"] == queue.get(x["id"], [])
        if x["id"] in queue and set(queue[x["id"]]) <= {"sample", "held_out"}:
            assert x["verification_status"] == "auto-checked"  # a spot check doesn't lower the status
    rows = list(csv.DictReader((out / "owner_review.csv").open()))
    assert [r["id"] for r in rows] == list(queue)
    row = next(r for r in rows if r["id"] == held[0]["id"])
    assert row["set"] == "held_out" and row["question"] == held[0]["text"]
    assert row["gold_sql"] == held[0]["gold"]["sql"]
    assert row["gold_result"].splitlines()[0] == " | ".join(held[0]["gold"]["result"]["columns"])
    assert row["expected_behavior"] == "answer" and row["decision"] == ""


def test_the_csv_shows_round_trip_sql_and_reason_and_perturbed_detail(tmp_path, no_aws):
    out, qs, _ = build(tmp_path, round_trips={"How many orders have shipped?": "SELECT 1 AS n"},
                       held_out_size=0)
    rows = {r["id"]: r for r in csv.DictReader((out / "owner_review.csv").open())}
    failed = next(x for x in qs if x["text"] == "How many orders have shipped?")
    assert rows[failed["id"]]["round_trip_sql"] == "SELECT 1 AS n"
    assert "differs from gold" in rows[failed["id"]]["round_trip_reason"]
    assert "round_trip" in rows[failed["id"]]["reasons"]


# --- importing the owner's edits -----------------------------------------------------------------------------

def edit_csv(path, edits):
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        r.update(edits.get(r["id"], {}))
    edited = path.with_name("edited.csv")
    with edited.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=review.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return edited


def test_importing_verifies_edits_gold_and_group_and_refreezes_sql(tmp_path, no_aws):
    out, qs, backends = build(tmp_path)
    held = read_jsonl(out / "held_out.jsonl")
    sha_before = json.loads((out / "build_config.json").read_text())["held_out"]["sha256"]
    h = held[0]
    sampled = next(x for x in qs if "sample" in x["owner_review"]["reasons"])
    edited = edit_csv(out / "owner_review.csv", {
        h["id"]: {"decision": "verified", "reviewer": "data-owner-1", "reviewed_on": "2026-12-01",
                  "gold_sql": "SELECT COUNT(*) AS n FROM orders WHERE status = 'pending'", "primary_group": "business-rule"},
        sampled["id"]: {"decision": "Verified", "notes": "fine"},
    })
    summary = review.import_(out, edited, backends.sql, reviewer="fallback")
    new_held = {x["id"]: x for x in read_jsonl(out / "held_out.jsonl")}[h["id"]]
    assert new_held["verification_status"] == "owner-verified"
    assert new_held["gold"]["sql"] == "SELECT COUNT(*) AS n FROM orders WHERE status = 'pending'"
    assert new_held["gold"]["result"] == {"columns": ["n"], "rows": [[1]]}  # run and frozen again
    assert new_held["primary_group"] == "business-rule"
    assert new_held["owner_review"]["reviewer"] == "data-owner-1"
    assert new_held["owner_review"]["reviewed_on"] == "2026-12-01"
    assert set(new_held["owner_review"]["changed"]) >= {"gold", "primary_group"}
    main_ = {x["id"]: x for x in read_jsonl(out / "questions.jsonl")}[sampled["id"]]
    assert main_["verification_status"] == "owner-verified" and main_["owner_review"]["reviewer"] == "fallback"
    assert main_["owner_review"]["notes"] == "fine" and main_["gold"] == sampled["gold"]
    # The held-out file changed, so its recorded hash follows; the import is recorded.
    config = json.loads((out / "build_config.json").read_text())
    assert config["held_out"]["sha256"] != sha_before
    assert config["held_out"]["sha256"] == hashlib.sha256((out / "held_out.jsonl").read_bytes()).hexdigest()
    assert config["owner_review"]["imports"][-1]["verified"] == sorted([h["id"], sampled["id"]])
    assert summary["edited"][h["id"]]
    # Importing the same file again changes nothing more.
    before = (out / "held_out.jsonl").read_bytes(), (out / "questions.jsonl").read_bytes()
    review.import_(out, edited, backends.sql, reviewer="fallback")
    assert ((out / "held_out.jsonl").read_bytes(), (out / "questions.jsonl").read_bytes()) == before


def test_a_rejected_question_is_not_run_and_its_variants_are_dropped(tmp_path, no_aws):
    out, qs, backends = build(tmp_path, review_fraction=1.0)
    vs = variants.read(out)
    source = next(x for x in qs if x["id"] == vs[0]["variant_of"])
    review.import_(out, edit_csv(out / "owner_review.csv", {source["id"]: {"decision": "rejected"}}), backends.sql)
    rejected = {x["id"]: x for x in read_jsonl(out / "questions.jsonl")}[source["id"]]
    assert rejected["verification_status"] == "owner-rejected"  # kept, for the record
    ids = {x["id"] for x in held_out.run_questions(out)}
    assert source["id"] not in ids
    assert not any(v["variant_of"] == source["id"] for v in held_out.run_questions(out) if variants.is_variant(v))
    assert all(v.get("dropped") for v in variants.read(out) if v["variant_of"] == source["id"])


def test_variants_follow_their_sources_edited_gold(tmp_path, no_aws):
    out, qs, backends = build(tmp_path, review_fraction=1.0, held_out_size=0)
    vs = variants.read(out)
    source = next(x for x in qs if x["id"] == vs[0]["variant_of"])
    new_sql = "SELECT COUNT(*) AS n FROM orders WHERE status = 'pending'"
    summary = review.import_(out, edit_csv(out / "owner_review.csv", {
        source["id"]: {"decision": "verified", "gold_sql": new_sql}}), backends.sql)
    after = [v for v in variants.read(out) if v["variant_of"] == source["id"]]
    assert after and all(v["gold"]["sql"] == new_sql for v in after)
    typo = next(v for v in after if v["variant_kind"] == "typo")
    assert typo["verification_status"] == "owner-verified"
    para = next(v for v in after if v["variant_kind"] == "paraphrase")
    # Its round trip matched the old gold, so it goes back to the owner.
    assert para["verification_status"] == "needs-owner-review"
    assert "paraphrase_gold_changed" in para["owner_review"]["reasons"]
    assert para["id"] in summary["requeued"]
    queue = {e["id"]: e["reasons"] for e in json.loads((out / "build_config.json").read_text())["owner_review_queue"]}
    assert "paraphrase_gold_changed" in queue[para["id"]]


def test_a_bad_row_stops_the_import_and_nothing_is_written(tmp_path, no_aws):
    out, qs, backends = build(tmp_path, review_fraction=1.0, held_out_size=0)
    a, b, c, d = qs[:4]
    before = (out / "questions.jsonl").read_bytes()
    edited = edit_csv(out / "owner_review.csv", {
        a["id"]: {"decision": "verified"},
        b["id"]: {"decision": "verified", "gold_sql": "DELETE FROM orders"},
        c["id"]: {"decision": "maybe"},
        d["id"]: {"decision": "verified", "primary_group": "lookups"},
    })
    with pytest.raises(SystemExit) as e:
        review.import_(out, edited, backends.sql)
    message = str(e.value)
    assert "single read-only query" in message and "'maybe'" in message and "'lookups'" in message
    assert (out / "questions.jsonl").read_bytes() == before


def test_the_review_commands_round_trip_through_the_cli(tmp_path, no_aws, monkeypatch, capsys):
    from context_evals import cli

    out, qs, backends = build(tmp_path)
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: backends)
    (out / "owner_review.csv").unlink()
    main(["review-export", "--set", str(out)])
    assert (out / "owner_review.csv").exists()
    first = next(csv.DictReader((out / "owner_review.csv").open()))["id"]
    edited = edit_csv(out / "owner_review.csv", {first: {"decision": "verified"}})
    main(["review-import", "--set", str(out), "--file", str(edited), "--reviewer", "owner"])
    assert "1 verified" in capsys.readouterr().out
    row = next(r for r in csv.DictReader((out / "owner_review.csv").open()) if r["id"] == first)
    assert row["decision"] == "verified" and row["reviewer"] == "owner"


def test_grade_and_report_leave_out_a_question_rejected_after_the_run(tmp_path, no_aws, fixture_set):
    from context_evals.grading import grade
    from context_evals.report import report

    set_dir, backends = fixture_set
    go(set_dir, tmp_path / "r", backends)
    first = read_jsonl(set_dir / "questions.jsonl")[0]
    path = set_dir / "build_config.json"
    config = json.loads(path.read_text())
    config["owner_review_queue"] = review.merge(config["owner_review_queue"], [{"id": first["id"], "reasons": ["sample"]}])
    path.write_text(json.dumps(config))
    review.export(set_dir)
    review.import_(set_dir, edit_csv(set_dir / "owner_review.csv", {first["id"]: {"decision": "rejected"}}),
                   backends.sql)
    graded = grade(set_dir, tmp_path / "r", backends)
    assert first["id"] not in {o["question_id"] for o in graded}
    assert "1 questions and 0 variants in this run were rejected" in report(set_dir, tmp_path / "r", backends)
