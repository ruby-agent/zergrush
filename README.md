# zergrush

Put a swarm of different models on one question, let them build on each other's ideas, and get back the ideas that many of them reached from different directions.

```sh
zergrush run recipe.yaml --out runs/
zergrush report runs/<run_id>
```

## Why

Ask one model for ideas ten times and you get the same ten ideas with different wording. Different model families, given different angles on the problem, actually disagree. zergrush runs a large number of short, cheap calls across families and then looks for **convergence across independent sources**: an idea that Claude, GPT, Gemini and DeepSeek each reached from a different angle is worth more than one that a single model repeated, however well a critic rates it.

A worker is one prompt and one answer. There is no shell, no tools and no agent loop, so a run of 50 to 200 workers is cheap, fast and safe to run in parallel.

## How a run works

1. **Spread.** Every model gets the task once per angle ("you are a 15-year-old who has never been inside", "assume the obvious fix was tried last year and failed", "find the cheapest path", …). Optionally repeated in several teams.
2. **Cross.** A few workers read the whole pool and propose new combinations of existing ideas.
3. **Judge.** Critics score the pool blind. A critic never scores ideas from its own family.
4. **Cluster.** One call groups the pool into clusters of the same underlying idea.
5. **Merge.** One call writes the final answer, citing the clusters it draws on.

Clusters are ranked by **size × source diversity**, where diversity is the number of distinct angles times the number of distinct model families in the cluster. The critic score is shown next to it and is never used to filter or order. Score filters reliably push a swarm toward the obvious and throw away the surprising ideas that are the reason to run one.

A typical report:

| # | cluster | size | angles | families | rank | critic |
|---|---|---|---|---|---|---|
| 1 | Teens walk friends over from the café that closes at 17:00 | 12 | 5 | 5 | 300 | 6.4 |
| 2 | Volunteer-led walking group from the school gate | 8 | 4 | 4 | 128 | 5.2 |
| 7 | Teen short films with premiere nights | 8 | 3 | 3 | 72 | 7.1 |

plus per-model and per-angle tables showing who contributed what, at what cost, and how much of it reached the top clusters. Clusters fed by a single model are often where the unexpected ideas are.

## Install

Python 3.11+. The only dependency is PyYAML; HTTP uses the standard library.

```sh
pip install -e .
zergrush run examples/ideas.yaml --out runs/ --dry-run   # offline, fake provider
python -m pytest                                          # needs pip install -e '.[test]'
```

## Models

Three APIs cover nearly everything:

- `anthropic`: Anthropic Messages API
- `openai-responses`: OpenAI Responses API
- `openai-chat`: any OpenAI-compatible chat completions endpoint (OpenRouter, vLLM, LiteLLM, your own router)

Each model has its own `base_url` and the name of the environment variable holding its key, so you can mix direct vendor APIs with an aggregator, or point everything at one LLM router that holds the credentials.

## Recipe

See [examples/ideas.yaml](examples/ideas.yaml).

```yaml
task: "..."              # what the swarm works on
context: "..."           # facts every worker sees (optional)
angles: ["...", "..."]   # one spread call per angle per model
models:
  - name: claude-sonnet          # label used in logs and reports
    family: claude               # critics never score their own family
    api: anthropic               # anthropic | openai-responses | openai-chat | fake
    model: claude-sonnet-5-5     # provider model id (defaults to name)
    base_url: https://api.anthropic.com   # optional; defaults per api
    key_env: ANTHROPIC_API_KEY
    price_in: 3.0                # USD per 1M tokens, optional
    price_out: 15.0
    max_tokens: 1500
    max_concurrency: 4           # optional, overrides budget.max_concurrency
    # temperature: 0.9           # only sent when set
    # extra: {...}               # merged into the request body
stages:
  spread:  {teams: 1, ideas_per_call: 3, models: []}
  cross:   {workers: 4, combos: 5}
  judge:   {critics_per_idea: 2, batch_size: 25, max_tokens: 4000}
  cluster: {model: claude-sonnet, max_tokens: 12000}
  merge:   {model: claude-sonnet, top_k: 10, max_tokens: 6000}
budget:
  max_usd: 2.0                # checked before every call, in-flight calls reserved
  max_calls: 300              # optional
  max_concurrency: 4          # per model
  max_total_concurrency: 8    # across all models, e.g. a router's per-key limit
```

Set a stage to `false` to skip it. Reasoning models spend part of `max_tokens` on thinking; give them more room or they come back empty. When the budget runs out, no new calls are sent, later stages are skipped, and everything gathered so far is still written and reportable.

## Output

`runs/<run_id>/`:

- `calls.jsonl`: every call with stage, worker, model, family, angle, prompt hash, text, tokens, cost, latency and error (and the prompt unless `log_prompts: false`)
- `pool.jsonl`: every idea with its author, angle and, for combinations, its sources
- `scores.json`, `clusters.json`, `final.md`, `summary.json`, `report.md`, and a copy of the recipe

## License

MIT
