# zergrush

Early but working: CLI, five stages, JSONL trace, budget, report.

A small controller for **many light LLM calls across different model families** (Claude, OpenAI, Gemini, DeepSeek, …), for when you want a swarm of different minds on one question instead of one agent working through a to-do list.

Not an agent framework. A "worker" here is one prompt plus context, one or two turns, no shell. That keeps a run of 50–200 workers cheap and safe to run in parallel.

## Shape of a run

1. **Spread**: teams × angles × models. Each worker gets the task plus one angle ("assume the user is a beginner", "find the cheapest path", …).
2. **Cross**: a few workers see the whole pool and combine ideas.
3. **Judge**: blind critics from other model families score the pool.
4. **Cluster** and **merge** into one answer, with the evidence of who proposed what.

Clusters are ranked by **size × source diversity** (distinct angles × distinct families).
The critic score is shown as a second column and never used as a filter: in practice,
score filters push the result toward the obvious and drop the surprising ideas a swarm is for.

Every call is written to JSONL (model, angle, text, tokens, cost), so you can see which models actually earn their place.

## Install and run

Python 3.11+. The only dependency is PyYAML (HTTP uses the standard library).

```sh
pip install -e .            # or: pip install -e '.[test]'
zergrush run examples/ideas.yaml --out runs/ --dry-run   # offline, fake provider
zergrush run examples/ideas.yaml --out runs/             # real calls; needs the keys in key_env
zergrush report runs/<run_id>
python -m pytest
```

`python -m zergrush ...` works too.

## Recipe

See [examples/ideas.yaml](examples/ideas.yaml). In short:

```yaml
task: "..."              # what the swarm works on
context: "..."           # facts every worker sees (optional)
angles: ["...", "..."]   # one per spread worker
models:
  - name: claude-sonnet          # label used in logs and reports
    family: claude               # judges never score their own family
    api: anthropic               # anthropic | openai-responses | openai-chat | fake
    model: claude-sonnet-5-5     # provider model id (defaults to name)
    base_url: https://api.anthropic.com   # optional; defaults per api
    key_env: ANTHROPIC_API_KEY
    price_in: 2.0                # USD per 1M tokens, optional
    price_out: 10.0
    max_tokens: 1500
    max_concurrency: 4           # optional, overrides budget.max_concurrency
    # temperature: 0.9           # only sent when set
    # extra: {...}               # merged into the request body
stages:
  spread:  {teams: 1, ideas_per_call: 3, models: []}   # teams × angles × models calls
  cross:   {workers: 4, combos: 5}                     # each worker sees the whole pool
  judge:   {critics_per_idea: 2, batch_size: 25}       # blind, other families only
  cluster: {model: claude-sonnet}                      # one call, no embeddings
  merge:   {model: claude-sonnet, top_k: 10}           # final answer citing [C1], [C2], …
budget:
  max_usd: 1.0         # checked before every call, with in-flight calls reserved
  max_calls: 200       # optional
  max_concurrency: 4   # per model
```

Set a stage to `false` to skip it. When the budget runs out, no new calls are sent, the
remaining stages are skipped, and everything gathered so far is still written and reportable.

## Output

`runs/<run_id>/`:

- `calls.jsonl`: one line per call with run_id, stage, worker_id, model, family, angle,
  prompt_hash, text, tokens_in, tokens_out, cost, latency, error (plus the prompt unless
  `log_prompts: false`)
- `pool.jsonl`: every idea with its id, author model/family, angle(s) and, for cross ideas, sources
- `scores.json`: critic scores per idea
- `clusters.json`: ranked clusters with size, angles, families, diversity, rank, critic mean
- `final.md`, `summary.json`, `report.md`, and a copy of the recipe

## Design notes

- One OpenAI-compatible or Anthropic endpoint per model family; works well behind an LLM router that holds the keys.
- Budget per run in money and in concurrency per model.
- CLI first, then an MCP tool so any agent can say "zerg it".

## License

MIT
