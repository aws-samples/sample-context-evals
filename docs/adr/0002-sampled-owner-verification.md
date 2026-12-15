# Gold is auto-checked, and owners verify only a sample

Customers have to be able to build their own eval set without much manual work,
and a data owner won't review 200+ questions. Every question passes automatic
checks: the gold runs and returns the same result twice, it's not a duplicate,
and an independent text-to-SQL round trip reproduces the result. A data owner
then reviews about 20% of each primary group, every question where most arms
disagree with gold, every perturbed question, and the whole held-out set. Each
question records its verification status, and the report states the mix.

## Considered options

- **Full owner review:** the most trustworthy option, but it makes the
  eval-set builder too costly for customers to use.
- **Automatic checks only:** no manual work, but gold errors would go unseen.
  The prototype's errors were in the questions and the judge, not the agents.

## Addendum (#9): a failed round trip goes to an owner instead of out of the set

The round trip doesn't have to pass. A question whose round trip fails stays
in the set with verification status `needs-owner-review`, and it's added to the
owner-review queue next to the 20% sample. The other automatic checks still
exclude a question that fails them.

The round trip sees only the question and the schema names (plus the catalog
when the writer used it). A question whose gold applies an unwritten business
rule or a governed definition can fail it even when the gold is right, and
those are the questions where knowledge sources should help. Excluding them
would bias the set toward what the floor arm can answer. A data owner can tell
a right gold from a wrong one. The round trip can't.
