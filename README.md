# zergrush

Work in progress.

A small controller for **many light LLM calls across different model families** (Claude, OpenAI, Gemini, DeepSeek, …), for when you want a swarm of different minds on one question instead of one agent working through a to-do list.

Not an agent framework. A "worker" here is one prompt plus context, one or two turns, no shell. That keeps a run of 50–200 workers cheap and safe to run in parallel.

## Shape of a run

1. **Spread**: teams × angles × models. Each worker gets the task plus one angle ("assume the user is a beginner", "find the cheapest path", …).
2. **Cross**: a few workers see the whole pool and combine ideas.
3. **Judge**: blind critics from other model families rank the pool.
4. **Cluster** and **merge** into one answer, with the evidence of who proposed what.

Every call is written to JSONL (model, angle, text, tokens, cost), so you can see which models actually earn their place.

## Design notes

- One OpenAI-compatible or Anthropic endpoint per model family; works great behind an LLM router that holds the keys.
- Budget per run in money and in concurrency per model.
- CLI first, then an MCP tool so any agent can say "zerg it".

## License

MIT
