# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Rebuilding a reviewed set (#31): build-set refuses an output set holding imported owner edits unless given
--overwrite-reviewed, before any model call, and says how to apply them again. review-import saves a copy of
every imported CSV in the set, which build-set leaves alone, so the edits can be imported into the rebuilt set."""

import datetime as dt

import pytest

from context_evals import review
from context_evals.builder import build_set
from context_evals.cli import main
from context_evals.files import read_jsonl

from test_held_out import build, edit_csv
from test_variants import setup as variant_setup

TODAY = dt.date(2026, 12, 1)
NEW_SQL = "SELECT COUNT(*) AS n FROM orders WHERE status = 'pending'"


def reviewed_set(tmp_path):
    """A built set with one imported edit (a held-out question's gold) and one rejection; the edited CSV is
    deleted afterwards, so only the set's saved copy remains."""
    out, qs, backends = build(tmp_path)
    held = read_jsonl(out / "held_out.jsonl")[0]
    edited = edit_csv(out / "owner_review.csv", {held["id"]: {"decision": "verified", "gold_sql": NEW_SQL},
                                                 qs[0]["id"]: {"decision": "rejected"}})
    summary = review.import_(out, edited, backends.sql, reviewer="owner", today=TODAY)
    edited.unlink()
    return out, backends, summary, [held["id"], qs[0]["id"]]


def snapshot(out):
    """The set's questions, with gold rows sorted: DuckDB may return an unordered GROUP BY in another order on
    a rebuild, which grading ignores (see #11 in docs/eval-design.md)."""
    def norm(q):
        g = q.get("gold") or {}
        if g.get("kind") == "sql":
            rows = sorted(g["result"]["rows"], key=repr)
            q = {**q, "gold": {**g, "result": {**g["result"], "rows": rows}}}
        return q
    return {f: [norm(q) for q in read_jsonl(out / f)] for f in ("questions.jsonl", "held_out.jsonl", "variants.jsonl")}


def rebuild(out, backends, **kw):
    log, _, _ = variant_setup(out.parent)
    return build_set(log, out, backends, **{"held_out_size": 50, "variant_fraction": 0.2, "review_fraction": 0.2,
                                            **kw})


def test_import_saves_a_copy_of_the_csv_once(tmp_path, no_aws):
    out, backends, summary, _ = reviewed_set(tmp_path)
    saved = out / summary["saved"]
    assert saved.parent.name == review.SAVED and saved.name == "001-edited.csv"
    # Importing the saved copy again saves nothing new.
    again = review.import_(out, saved, backends.sql, reviewer="owner", today=TODAY)
    assert again["saved"] == summary["saved"]
    assert [p.name for p in (out / review.SAVED).iterdir()] == ["001-edited.csv"]


def test_build_set_refuses_a_reviewed_set_before_any_model_call(tmp_path, no_aws, monkeypatch):
    out, backends, summary, decided = reviewed_set(tmp_path)
    before = snapshot(out)
    monkeypatch.setattr(type(backends), "for_builder", lambda self: pytest.fail("the build started"))
    with pytest.raises(SystemExit) as e:
        rebuild(out, backends)
    message = str(e.value)
    assert all(i in message for i in decided)  # names the edits it would lose
    assert "--overwrite-reviewed" in message
    assert str(out / summary["saved"]) in message and "review-import" in message
    assert snapshot(out) == before


def test_overwrite_reviewed_rebuilds_and_the_saved_csv_reapplies_the_edits(tmp_path, no_aws, capsys):
    out, backends, summary, decided = reviewed_set(tmp_path)
    before = snapshot(out)
    rebuild(out, backends, overwrite_reviewed=True)
    err = capsys.readouterr().err
    assert "warning: overwriting" in err and str(out / summary["saved"]) in err
    assert review.imported(out)["ids"] == []  # the owner edits are gone from the rebuilt set...
    assert (out / summary["saved"]).exists()  # ...but their saved CSV isn't
    review.import_(out, out / summary["saved"], backends.sql, reviewer="owner", today=TODAY)
    assert snapshot(out) == before
    # A rebuilt set with nothing imported yet is rebuilt without the flag.
    rebuild(out, backends, overwrite_reviewed=True)
    rebuild(out, backends)


def test_the_cli_takes_overwrite_reviewed(tmp_path, no_aws, monkeypatch):
    from context_evals import cli

    out, backends, _, decided = reviewed_set(tmp_path)
    log, _, _ = variant_setup(tmp_path)
    monkeypatch.setattr(cli, "make_backends", lambda sql, llm_, **k: backends)
    args = ["build-set", "--log", str(log), "--out", str(out), "--grouper", "none", "--variant-fraction", "0.2",
            "--perturbed", "0"]
    with pytest.raises(SystemExit) as e:
        main(args)
    assert decided[0] in str(e.value)
    main([*args, "--overwrite-reviewed"])
    assert review.imported(out)["ids"] == []
