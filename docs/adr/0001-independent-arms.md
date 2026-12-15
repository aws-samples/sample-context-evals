# Arms are independent, not cumulative

The prototype stacked its tiers (baseline → catalog → context → agentic), so the
Context tier also had the Glue tools and its gain mixed the two effects. Here
every arm is the floor arm plus exactly one knowledge source, so the difference
from the floor is that source's effect alone. Arm F gets whatever AWS Context
ingested, which may include the catalog, because that's how it runs in
production; it gets no separate Glue tools. Results from the prototype aren't
comparable with results from this design.
