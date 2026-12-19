import assert from 'node:assert/strict';
import { after, describe, it } from 'node:test';
import { FULL_POLICY, TOOLS_ONLY, Workspace, connectorWithHost, sleep, until, type Host, type Incoming } from './harness.js';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { endText, FINAL_CHARS } from '../src/summary.js';

const workspaces: Workspace[] = [];
const hosts: Host[] = [];
after(async () => { for (const h of hosts) await h.close().catch(() => {}); for (const w of workspaces) w.destroy(); });

function workspace() { const w = new Workspace(); workspaces.push(w); return w; }
async function host(ws: Workspace, opts: Parameters<typeof connectorWithHost>[1] = {}) {
  const h = await connectorWithHost(ws, opts); hosts.push(h); return h;
}
const ends = (h: Host) => h.incoming.filter((m) => m.messageId.endsWith(':end'));
const TASK = 'Name a new public library for teenagers.\nSecond line of the brief.';

async function waitDone(h: Host, runId: string) {
  return until('run done', async () => {
    const st = (await h.tool('zerg_status', { run_id: runId })).structuredContent;
    return st.done ? st : false;
  }, 60_000);
}

describe('zergrush-mcpl', () => {
  it('registers zerg:runs, pushes an ambient start and one addressed end with the summary', async () => {
    const ws = workspace();
    const h = await host(ws);
    assert.ok(h.init.capabilities.experimental.mcpl.featureSets.some((f: any) => f.name === 'zergrush'));
    assert.equal((h.receipt as any).accepted, true);
    assert.equal((h.receipt as any).mode, 'full');

    const tools = ((await h.request('tools/list', {})) as any).tools;
    assert.deepEqual(tools.map((t: any) => t.name).sort(), ['zerg_list', 'zerg_result', 'zerg_start', 'zerg_status']);
    const startDesc: string = tools.find((t: any) => t.name === 'zerg_start').description;
    assert.match(startDesc, /pushed to you as a message on the zerg:runs channel/);
    assert.doesNotMatch(startDesc, /every 30-60 seconds until done/);

    const started = await h.tool('zerg_start', { task: TASK, context: 'Small town, two staff.' });
    assert.ok(!started.isError, started.content[0]!.text);
    const runId: string = started.structuredContent.run_id;
    assert.match(started.structuredContent.next, /pushed to you on the zerg:runs channel/);

    await until('registration', () => h.registers.length > 0);
    const ch = h.registers[0]![0]!;
    assert.equal(ch.id, 'zerg:runs');
    assert.equal(ch.label, 'zergrush runs');
    assert.equal(ch.initiallyOpen, true);

    const start = await until('started note', () => h.incoming.find((m) => m.messageId === `${runId}:started`));
    assert.equal(start.channelId, 'zerg:runs');
    assert.ok(start.tags.includes('chat:ambient'));
    assert.ok(!start.tags.includes('chat:addressed') && !start.tags.includes('surface:turn'));
    assert.match(start.content[0]!.text, /Name a new public library for teenagers\./);

    const end: Incoming = await until('end push', () => ends(h)[0], 60_000);
    assert.equal(end.channelId, 'zerg:runs');
    assert.equal(end.threadId, runId);
    assert.ok(end.tags.includes('chat:addressed') && end.tags.includes('surface:turn'));
    assert.ok(!end.tags.includes('chat:ambient'));
    const text = end.content[0]!.text;
    assert.match(text, /^zergrush run done: Name a new public library for teenagers\.\n/);
    assert.doesNotMatch(text, /Second line of the brief/);
    assert.match(text, /\$\d+\.\d{4}, \d+ calls, \d+ ideas, \d+ clusters/);
    assert.match(text, /\n1\. \[C1\] /);
    assert.doesNotMatch(text, /\n6\. \[/);
    assert.match(text, /\nFinal answer:\n/);
    assert.ok(text.includes(`run_id ${runId}. Call zerg_result`));
    const md = end.metadata;
    assert.equal(md.runId, runId);
    assert.equal(md.status, 'done');
    assert.ok(md.cost > 0 && md.ideas > 0 && md.clusters > 0);

    // The result agrees with the push, and polling a while longer pushes nothing more.
    const res = await h.tool('zerg_result', { run_id: runId });
    assert.equal(res.structuredContent.cost_usd, md.cost);
    await sleep(1_000);
    assert.equal(ends(h).length, 1);
    assert.equal(h.incoming.filter((m) => m.messageId === `${runId}:started`).length, 1);
    await h.close();

    // A new connector on the same runs dir does not push it again.
    const h2 = await host(ws);
    await sleep(1_000);
    assert.equal(ends(h2).length, 0);
    assert.equal((await h2.tool('zerg_list')).structuredContent.runs[0].run_id, runId);
  });

  it('queues the end while push is not granted and pushes it once it is', async () => {
    const ws = workspace();
    const h = await host(ws, { policy: TOOLS_ONLY });
    const started = await h.tool('zerg_start', { task: 'Ways a shared kitchen rota fails.' });
    const runId = started.structuredContent.run_id;
    assert.match(started.structuredContent.next, /zerg_status/); // no push promised
    await waitDone(h, runId);
    await sleep(500);
    assert.equal(h.incoming.length, 0);
    assert.equal(h.registers.length, 0);

    await h.request('featureSets/update', FULL_POLICY);
    const end = await until('queued end', () => ends(h)[0]);
    assert.equal(end.metadata.runId, runId);
    assert.ok(end.tags.includes('chat:addressed'));
    await sleep(500);
    assert.equal(ends(h).length, 1);
  });

  it('retries a push the host failed, without duplicates', async () => {
    const ws = workspace();
    let failures = 2;
    const h = await host(ws, { failIncoming: () => failures-- > 0 });
    const runId = (await h.tool('zerg_start', { task: 'Names for a tool library.' })).structuredContent.run_id;
    const end = await until('end after retries', () => ends(h)[0], 60_000);
    assert.equal(end.metadata.runId, runId);
    assert.ok(h.refused() >= 2);
    await sleep(800);
    assert.equal(ends(h).length, 1);
  });

  it('pushes a budget stop as addressed, with partial results', async () => {
    const ws = workspace();
    const h = await host(ws);
    const runId = (await h.tool('zerg_start', { task: 'Cheap ways to cool a classroom.', max_usd: 0.001 })).structuredContent.run_id;
    const end = await until('end push', () => ends(h)[0], 60_000);
    assert.equal(end.metadata.runId, runId);
    assert.equal(end.metadata.status, 'stopped_by_budget');
    assert.ok(end.tags.includes('chat:addressed') && end.tags.includes('surface:turn'));
    assert.match(end.content[0]!.text, /^zergrush run stopped by budget/);
  });

  it('pushes an end left unpushed by an earlier connector', async () => {
    const ws = workspace();
    const a = await host(ws, { policy: TOOLS_ONLY });
    const runId = (await a.tool('zerg_start', { task: 'Ways to get neighbours to swap tools.' })).structuredContent.run_id;
    await waitDone(a, runId);
    await a.close();

    const b = await host(ws);
    const end = await until('recovered end', () => ends(b)[0], 30_000);
    assert.equal(end.metadata.runId, runId);
    assert.match(end.content[0]!.text, /Ways to get neighbours to swap tools\./);
    await sleep(500);
    assert.equal(ends(b).length, 1);
  });

  it('plain MCP mode: tools work, nothing is pushed', async () => {
    const ws = workspace();
    const h = await host(ws, { mcpl: false });
    assert.equal(h.init.capabilities.experimental, undefined);
    const tools = ((await h.request('tools/list', {})) as any).tools;
    assert.match(tools.find((t: any) => t.name === 'zerg_start').description, /every 30-60 seconds until done/);
    const started = await h.tool('zerg_start', { task: 'Names for a repair cafe.' });
    const runId = started.structuredContent.run_id;
    const st = await waitDone(h, runId);
    assert.equal(st.status, 'done');
    const res = await h.tool('zerg_result', { run_id: runId, top: 3 });
    assert.match(res.content[0]!.text, /## Final answer/);
    assert.equal(res.structuredContent.clusters.length, 3);
    const bad = await h.tool('zerg_status', { run_id: 'nope' });
    assert.equal(bad.isError, true);
    await sleep(500);
    assert.equal(h.incoming.length, 0);
    assert.equal(h.registers.length, 0);
    assert.match(h.stderr(), /plain MCP mode\): push is unavailable/);
  });

  it('never logs keys from the environment', async () => {
    const ws = workspace();
    const secret = 'sk-test-' + 'x'.repeat(24);
    const h = await host(ws, { env: { ANTHROPIC_API_KEY: secret, OPENAI_API_KEY: secret } });
    await h.tool('zerg_start', { task: 'Ways a garden share fails.' });
    await until('end push', () => ends(h)[0], 60_000);
    await h.close();
    assert.ok(!h.stderr().includes(secret));
  });

  it('summary text caps the final answer and lists at most five clusters', () => {
    const clusters = Array.from({ length: 8 }, (_, i) => ({ id: `C${i + 1}`, title: `idea ${i + 1}`, size: 9 - i, angles: [1, 2], families: [1], critic_mean: 6 }));
    const text = endText({
      runId: 'r1', status: 'done', task: 'First line\nsecond', cost: 0.5, calls: 40, ideas: 30, clusterCount: 8,
      clusters, final: 'x'.repeat(FINAL_CHARS + 500),
    });
    assert.match(text, /^zergrush run done: First line\n\$0\.5000, 40 calls, 30 ideas, 8 clusters\./);
    assert.match(text, /\n5\. \[C5\] idea 5 \(5, 2x1, 6\.0\)/);
    assert.doesNotMatch(text, /\[C6\]/);
    assert.ok(text.includes('x'.repeat(FINAL_CHARS) + '…'));
    assert.ok(!text.includes('x'.repeat(FINAL_CHARS + 1)));
    assert.match(text, /run_id r1\. Call zerg_result/);
    assert.doesNotMatch(text, /Backtest/);
  });

  it('summary text adds one backtest line when the run had a truth file', () => {
    const text = endText({
      runId: 'r2', status: 'done', task: 't', cost: 0.1, calls: 5, ideas: 9, clusterCount: 3, clusters: [], final: '',
      backtest: { targets: 4, found_full: 1, found_partial: 3, not_found: 1 },
    });
    assert.match(text, /clusters\.\nBacktest: recall 1\/4 full \(25%\), 3\/4 partial \(75%\); 1 target never found\.\n/);
    assert.equal(text.match(/Backtest/g)!.length, 1);
  });

  it('passes truth_path through and pushes the backtest line with the end', async () => {
    const ws = workspace();
    const truth = join(ws.dir, 'truth.yaml');
    writeFileSync(truth, 'targets:\n  - {id: T1, text: shared checklist}\n  - {id: T2, text: a quarterly offsite}\n');
    const h = await host(ws);
    const tools = ((await h.request('tools/list', {})) as any).tools;
    assert.ok(tools.find((t: any) => t.name === 'zerg_start').inputSchema.properties.truth_path);
    const started = await h.tool('zerg_start', { task: 'Backtest me.', angles: ['a1', 'a2'], truth_path: truth });
    assert.ok(!started.isError, started.content[0]!.text);
    assert.equal(started.structuredContent.backtest_targets, 2);
    const end: Incoming = await until('end push', () => ends(h)[0], 60_000);
    assert.match(end.content[0]!.text, /\nBacktest: recall 1\/2 full \(50%\), 1\/2 partial \(50%\); 1 target never found\.\n/);
    await h.close();
  });
});
