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
- `backtest.json` for a backtest (below)

## Backtest

To find out whether a recipe would have found what really happened, cut the context off at a date, write down what happened after it in a truth file, and run with it:

```sh
zergrush run recipe.yaml --truth truth.yaml --out runs/     # or truth: truth.yaml in the recipe
```

```yaml
targets:
  - id: T1
    text: "A group of students starts a homework hour in the meeting room right after school."
    notes: "Started by the students themselves."   # optional, for the judges
```

See [examples/truth.example.yaml](examples/truth.example.yaml). The workers never see the truth file. After clustering, a `match` stage sends the pool, in batches, to blind matcher judges from different families (the first model of each family, two by default), each with every target. A judge says, per idea and target, full, partial or none. An idea fully matches a target when every judge says full, and partially when at least one says full or partial.

```yaml
stages:
  match: {judges: 2, batch_size: 30, models: [], max_tokens: 6000}
```

The report gets a Backtest section: per target, whether it was found and at what level, by which models, families and angles, at which stage, and in which cluster at which rank position; recall at full and partial over the whole pool and within the top 5 and top 10 clusters; the targets nobody found; and how often the judges agreed. `backtest.json` has all of it, including every idea that matched and every disagreement.

Recall within the top clusters is the number to watch: it tells you whether ranking by size × source diversity puts the truth where a reader would look.

## MCP

`zergrush mcp` serves the swarm to an agent over stdio, so the agent can hand an open question to many different models in the middle of its own work. The models, default stages and budget come from a models file ([examples/models.example.yaml](examples/models.example.yaml)); the agent supplies the task, the context and, if it likes, the angles. Without angles, the first model proposes six.

```sh
zergrush mcp --runs-dir ~/zerg-runs --models models.yaml            # or: zergrush-mcp ...
zergrush mcp --runs-dir ~/zerg-runs --models models.yaml --dry-run  # offline, fake provider
```

Claude Code:

```sh
claude mcp add zergrush -- zergrush mcp --runs-dir ~/zerg-runs --models ~/zerg/models.yaml
```

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.zergrush]
command = "zergrush"
args = ["mcp", "--runs-dir", "/home/you/zerg-runs", "--models", "/home/you/zerg/models.yaml"]
```

The server reads API keys from the environment variables named in `key_env`, so they have to be set where the agent starts it.

A run takes minutes, so the tools don't block:

- `zerg_start`: task, context, angles, models (a subset of the models file), max_usd, or `recipe_path` to run an existing recipe, and `truth_path` for a backtest. Returns a `run_id` at once.
- `zerg_status`: current stage, calls, cost, errors, and whether it is done.
- `zerg_result`: the final answer, the top clusters table and the cost.
- `zerg_list`: recent runs in the runs directory.

Runs land in `--runs-dir` like any other run, so `zergrush report` works on them too.

## MCPL (push and wake)

With plain MCP the agent has to remember to poll, and a result that lands while it is idle waits until someone asks. [connectors/mcpl](connectors/mcpl) is an MCPL server that serves the same four tools and pushes each run's result back to the agent that started it, as a message on a `zerg:runs` channel:

- when a run starts, a short note tagged `chat:ambient`, which doesn't wake anyone;
- when it ends (done, stopped by budget, or failed), the status, the task, cost and calls, for a backtest the recall (full and partial) and the number of targets never found, the top five clusters, the start of the final answer and the `run_id` for `zerg_result`, tagged `chat:addressed` and `surface:turn`, with `{runId, status, cost, ideas, clusters}` as metadata.

Each run's end is pushed exactly once. If the host can't take it at that moment, it waits and goes out as soon as the host can; an end that never got out before the connector stopped goes out the next time it starts on the same runs directory.

It runs one `zergrush mcp` child and passes the tools through, so the runs live inside the connector: they carry on while the agent is idle and stop when the connector stops.

```sh
cd connectors/mcpl && npm install && npm run build
ZERGRUSH_RUNS_DIR=~/zerg-runs ZERGRUSH_MODELS=~/zerg/models.yaml node dist/src/index.js --stdio
```

- `ZERGRUSH_BIN`: the zergrush executable (default `zergrush` on `PATH`)
- `ZERGRUSH_RUNS_DIR`: runs directory (default `~/zerg-runs`)
- `ZERGRUSH_MODELS`: the models file
- `ZERGRUSH_DRY_RUN=1`: fake provider for every model, offline

API keys pass through the environment to zergrush untouched. Without an MCPL host it works as a plain MCP server and the agent polls as usual.

Hosts should wake the agent on `chat:addressed` (connectome does by default).

## License

MIT
