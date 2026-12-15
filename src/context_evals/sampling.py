# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Traffic share per primary group, and the stratified, seeded sample of the eval set.

Traffic share counts distinct users per query fingerprint and sums them over
the group's fingerprints, out of the same sum over all human traffic. One user
refreshing one dashboard all day counts once.

The sample is stratified by primary group with equal allocation (see
`allocate`), so small groups get enough questions to measure; the report
reweights by traffic share. It's seeded, so the same log, grouper and seed
always give the same eval set.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from context_evals.querylog import Candidate


def traffic_share(candidates: Sequence[Candidate], groups: Mapping[str, str | None]) -> list[dict]:
    """One entry per primary group, ordered by group name (ungrouped first). `groups` maps fingerprint to group."""
    users: dict[str | None, int] = {}
    fps: dict[str | None, int] = {}
    for c in candidates:
        g = groups[c.fingerprint]
        users[g] = users.get(g, 0) + c.distinct_users
        fps[g] = fps.get(g, 0) + 1
    total = sum(users.values())
    return [{"primary_group": g, "distinct_users": users[g], "fingerprints": fps[g],
             "share": users[g] / total if total else 0.0}
            for g in sorted(users, key=_group_order)]


def _group_order(g: str | None) -> tuple[bool, str]:
    return (g is not None, g or "")


def allocate(group_sizes: Mapping[str | None, int], size: int | None) -> dict[str | None, int]:
    """How many questions each group gets: equal shares, capped at what the group has, with the
    rest passed on to groups that have more. Leftover single questions go to groups in name order.
    With no size, every group gets everything."""
    if size is None:
        return dict(group_sizes)
    alloc = {g: 0 for g in group_sizes}
    remaining = size
    open_ = [g for g in sorted(group_sizes, key=_group_order) if group_sizes[g] > 0]
    while remaining > 0 and open_:
        share, extra = divmod(remaining, len(open_))
        for i, g in enumerate(open_):
            give = min(share + (1 if i < extra else 0), group_sizes[g] - alloc[g])
            alloc[g] += give
            remaining -= give
        open_ = [g for g in open_ if alloc[g] < group_sizes[g]]
    return alloc


def draw_order(candidates: Sequence[Candidate], groups: Mapping[str, str | None],
               seed: int) -> dict[str | None, list[Candidate]]:
    """Each group's candidates in a seeded random order. Drawing takes from the front, and a
    drawn candidate that fails (say, its gold SQL errors) is replaced by the next one.

    The order depends only on the seed, the group name and the fingerprints, not on log order."""
    out: dict[str | None, list[Candidate]] = {}
    for c in sorted(candidates, key=lambda c: c.fingerprint):
        out.setdefault(groups[c.fingerprint], []).append(c)
    for g, members in out.items():
        random.Random(f"{seed}:{g}").shuffle(members)
    return {g: out[g] for g in sorted(out, key=_group_order)}


def proportional(group_sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """`total` split across groups in proportion to their size: largest remainder, ties by group name. A group
    never gets more than it has, since total is at most the sum of the sizes."""
    pool = sum(group_sizes.values())
    exact = {g: total * n / pool for g, n in group_sizes.items()} if pool else {}
    quota = {g: int(x) for g, x in exact.items()}
    for g in sorted(exact, key=lambda g: (-(exact[g] - quota[g]), g))[:total - sum(quota.values())]:
        quota[g] += 1
    return quota


def ranked(questions: Sequence[dict], *salt: object) -> list[dict]:
    """The questions ranked by SHA-256 of the salt (the seed and a purpose) and each id: a seeded order that
    doesn't depend on the set's order, where a question's rank doesn't depend on the others."""
    import hashlib

    prefix = ":".join(map(str, salt))
    return sorted(questions, key=lambda q: hashlib.sha256(f"{prefix}:{q['id']}".encode()).hexdigest())
