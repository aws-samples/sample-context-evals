# The question writer never sees AWS Context

When the eval-set builder turns a logged query into a natural-language question,
the LLM needs to know what cryptic columns mean. It sees the SQL plus any real
phrasing found near it (ticket text, chat, dashboard titles), and it may fall back
to the data catalog. It never sees AWS Context, because questions written from
Context's contents would favor arms F and G, which is the bias that undermined
the prototype. The catalog fallback biases questions toward arm B instead. That
bias is smaller and measurable: each question records which input was used, and
the report breaks results down by it.
