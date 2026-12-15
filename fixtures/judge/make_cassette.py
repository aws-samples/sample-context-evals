# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Write cassette.jsonl: hand-written judge responses, keyed and prompt-hashed like a recording.

Rerun after changing the judge prompt or the fixture question (replay refuses a stale prompt):

  uv run python fixtures/judge/make_cassette.py
"""

import json
from pathlib import Path

from context_evals import judge
from context_evals.llm import _complete_key, sha256

here = Path(__file__).resolve().parent
q = json.loads((here / "questions.jsonl").read_text().splitlines()[0])

S, M, C = "supported", "missing", "contradicted"
cases = [
    ("Within 30 days of delivery, refunded to the original payment method.",
     [(S, "States the 30-day window from delivery."), (S, "Says the refund goes to the original payment method.")],
     "Both facts are stated."),
    ("You can get a refund within 30 days of delivery.",
     [(S, "States the 30-day window from delivery."), (M, "Doesn't say where the refund goes.")],
     "The window is right but the refund destination is missing."),
    ("Refunds are allowed within 14 days of delivery, to the original payment method.",
     [(C, "Says 14 days, not 30."), (S, "Says the refund goes to the original payment method.")],
     "The refund window is wrong."),
    ("Please contact customer support about refunds.",
     [(M, "No refund window is given."), (M, "Doesn't say where the refund goes.")],
     "The answer states neither fact."),
]

lines = []
for model in (judge.JUDGE_MODEL,):
    for answer, ratings, reason in cases:
        key = _complete_key(judge.PURPOSE, f"{q['id']}: {answer}", model)
        output = {"assertions": [{"id": i, "verdict": v, "reason": r} for i, (v, r) in enumerate(ratings, 1)],
                  "reason": reason}
        lines.append(json.dumps({"request": {**key, "prompt_sha256": sha256(judge.prompt(q, answer))},
                                 "response": {"output": output, "cost_usd": 0.002}}))
(here / "cassette.jsonl").write_text("\n".join(lines) + "\n")
print(f"wrote {len(lines)} entries")
