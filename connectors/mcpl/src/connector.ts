import { McplConnection, method } from '@animalabs/mcpl-core';
import type { JsonRpcId } from '@animalabs/mcpl-core';
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { EMPTY_GRANT, buildReceipt, capabilityGranted, narrowGrant, parsePolicy } from './mcpl05.js';
import type {
  FeatureSetDeclaration05, FeatureSetMap, FeatureSetWireEntry, Grant,
  InitializeCapabilities05, McplInitializeResult05,
} from './mcpl05.js';
import { endText, firstLine, startedText, TOP_CLUSTERS, type BacktestBrief, type EndStatus, type RunEnd } from './summary.js';
import { ZergChild, type ToolResult } from './zerg.js';

export interface Options {
  /** The zergrush executable (ZERGRUSH_BIN), started as `<bin> mcp ...`. */
  bin: string;
  runsDir: string;
  models?: string;
  dryRun: boolean;
  /** How often the connector checks its own runs for an end (ms). Local and cheap. */
  pollMs: number;
  restartMs: number;
  /** After a connector restart, still push the end of runs started up to this long ago (ms). 0 = never. */
  recoverMs: number;
}

export function optionsFromEnv(env = process.env): Options {
  const num = (v: string | undefined, d: number) => (v !== undefined && v !== '' && Number.isFinite(Number(v)) && Number(v) >= 0 ? Number(v) : d);
  const home = env.HOME || homedir();
  const expand = (p: string) => (p === '~' ? home : p.startsWith('~/') ? join(home, p.slice(2)) : p);
  return {
    bin: expand(env.ZERGRUSH_BIN || 'zergrush'),
    runsDir: expand(env.ZERGRUSH_RUNS_DIR || join(home, 'zerg-runs')),
    models: env.ZERGRUSH_MODELS ? expand(env.ZERGRUSH_MODELS) : undefined,
    dryRun: /^(1|true|yes)$/i.test(env.ZERGRUSH_DRY_RUN ?? ''),
    pollMs: num(env.ZERGRUSH_POLL_MS, 5_000) || 5_000,
    restartMs: num(env.ZERGRUSH_RESTART_MS, 2_000),
    recoverMs: num(env.ZERGRUSH_RECOVER_HOURS, 24) * 3_600_000,
  };
}

export function log(...a: unknown[]): void { console.error('[zergrush-mcpl]', ...a); }

export const CHANNEL_ID = 'zerg:runs';
const CHANNEL = {
  id: CHANNEL_ID, type: 'zergrush', label: 'zergrush runs', direction: 'inbound' as const,
  address: { runsDir: '' }, initiallyOpen: true,
};
/** Per-run file noting that this connector started the run and whether its end was pushed. */
export const MARKER = '.mcpl-push.json';

const FS_NAME = 'zergrush';
const featureSetDecl: FeatureSetDeclaration05 = {
  description: 'zergrush swarm runs: start, check and read runs; each run\'s result is pushed back on zerg:runs when it ends',
  uses: ['tools', 'channels.register', 'channels.incoming'],
  rollback: false,
};
const declaredFeatureSets: FeatureSetMap = { [FS_NAME]: featureSetDecl };
const featureSets: FeatureSetWireEntry[] = [{ name: FS_NAME, ...featureSetDecl }];

const POLL_HINT = /Then call zerg_status every 30-60 seconds until done is true, and read the answer with zerg_result\./;
const PUSH_HINT = 'When the run ends its result is pushed to you as a message on the zerg:runs channel, so there is '
  + 'no need to poll; zerg_status shows progress meanwhile and zerg_result the full answer.';
const PUSH_NEXT = 'The result will be pushed to you on the zerg:runs channel when the run ends; no need to poll. '
  + 'zerg_status shows progress meanwhile.';

interface ReqMsg { id: JsonRpcId; method: string; params?: unknown; }
interface NotifMsg { method: string; params?: unknown; }

interface Watched { runId: string; task: string; dir: string; }
interface Marker { started: number; task: string; pushed: number | null; }

type Incoming = {
  channelId: string; messageId: string; threadId: string; author: { id: string; name: string };
  timestamp: string; content: Array<{ type: 'text'; text: string }>; metadata: Record<string, unknown>; tags: string[];
};

export class ZergConnector {
  private conn: McplConnection | null = null;
  readonly zerg: ZergChild;
  private mcplEnabled = false;
  private grant: Grant = EMPTY_GRANT;
  private policyReady = false;
  private registered = false;
  private registering: Promise<void> | null = null;
  private channelClosed = false;

  /** Runs this connector started and is waiting on. */
  private watched = new Map<string, Watched>();
  /** Ends waiting for the host, by run id. */
  private queue = new Map<string, Incoming>();
  /** Runs whose end the host has taken. Never pushed again. */
  private pushed = new Set<string>();
  private timer: NodeJS.Timeout | null = null;
  private ticking = false;
  private flushing: Promise<void> | null = null;

  constructor(private readonly opts: Options) {
    this.zerg = new ZergChild({ bin: opts.bin, runsDir: opts.runsDir, models: opts.models, dryRun: opts.dryRun, restartMs: opts.restartMs, log });
  }

  // ------------------------------------------------------------------ lifecycle
  async serve(conn: McplConnection): Promise<void> {
    this.conn = conn;
    conn.on('error', (e: Error) => log('connection error:', e.message));
    this.recover();
    this.zerg.start().catch((e) => log((e as Error).message));
    this.timer = setInterval(() => { void this.tick(); }, this.opts.pollMs);
    await this.handleInitialize();
    try {
      while (!conn.isClosed) {
        const msg = await conn.nextMessage();
        if (msg.type === 'request') void this.handleRequest(msg.request as ReqMsg);
        else this.handleNotification(msg.notification as NotifMsg);
      }
    } catch (e) {
      if ((e as Error).name !== 'ConnectionClosedError') log('connection error:', e);
    }
    this.conn = null;
  }

  /** Stop polling and stop zergrush; runs still going end with it. */
  async stop(): Promise<void> {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    const left = this.watched.size + this.queue.size;
    if (left) log(`stopping with ${this.watched.size} run(s) going and ${this.queue.size} end(s) not yet pushed`);
    await this.zerg.stop();
  }

  private async handleInitialize(): Promise<void> {
    const conn = this.conn!;
    const msg = await conn.nextMessage();
    if (msg.type !== 'request' || msg.request.method !== 'initialize') { log('expected initialize'); conn.close(); return; }
    const params = msg.request.params as { capabilities?: { experimental?: { mcpl?: unknown } } } | undefined;
    this.mcplEnabled = params?.capabilities?.experimental?.mcpl !== undefined;
    const capabilities: InitializeCapabilities05 = {
      tools: {},
      ...(this.mcplEnabled ? { experimental: { mcpl: { version: '0.5', pushEvents: false, channels: { register: true, incoming: true }, featureSets } } } as unknown as InitializeCapabilities05 : {}),
    };
    const result: McplInitializeResult05 & { instructions?: string } = {
      protocolVersion: '2024-11-05', capabilities, serverInfo: { name: 'zergrush-mcpl', version: '0.1.0' },
      instructions: 'zergrush puts many different LLMs on one open question and returns the ideas that several of them '
        + 'reached independently. Runs take minutes: zerg_start returns a run_id at once. '
        + (this.mcplEnabled ? 'The result is pushed to you on the zerg:runs channel when the run ends.' : 'Poll zerg_status until done, then zerg_result.'),
    };
    conn.sendResponse(msg.request.id, result);
    if (!this.mcplEnabled) {
      log(`initialize answered (plain MCP mode): push is unavailable; tools are served, poll zerg_status for results. runs=${this.opts.runsDir}`);
      return;
    }
    log(`initialize answered (MCPL mode; awaiting featureSets/update policy). runs=${this.opts.runsDir}`);
  }

  // ------------------------------------------------------------------ requests
  private async handleRequest(req: ReqMsg): Promise<void> {
    const conn = this.conn;
    if (!conn || conn.isClosed) return;
    const params = (req.params ?? {}) as Record<string, any>;
    try {
      switch (req.method) {
        case 'ping': conn.sendResponse(req.id, {}); break;
        case 'tools/list': conn.sendResponse(req.id, { tools: await this.listTools() }); break;
        case 'tools/call': conn.sendResponse(req.id, await this.callTool(params.name, params.arguments)); break;
        case method.FEATURE_SETS_UPDATE: this.onPolicyRequest(req); break;
        case 'channels/list': conn.sendResponse(req.id, { channels: this.registered ? [this.descriptor()] : [] }); break;
        case 'channels/open': {
          if (params.channelId !== CHANNEL_ID) { conn.sendError(req.id, -32602, `unknown channel ${String(params.channelId)}`); break; }
          this.channelClosed = false;
          conn.sendResponse(req.id, { channel: this.descriptor() });
          void this.flush();
          break;
        }
        case 'channels/close': {
          if (params.channelId !== CHANNEL_ID) { conn.sendResponse(req.id, { closed: false }); break; }
          this.channelClosed = true;
          log('zerg:runs closed by the host; run ends are held until it is opened again');
          conn.sendResponse(req.id, { closed: true });
          break;
        }
        case 'channels/publish': conn.sendResponse(req.id, { delivered: false, reason: 'zerg:runs only carries run results; use zerg_start to start a run' }); break;
        default: conn.sendError(req.id, -32601, `Method not found: ${req.method}`);
      }
    } catch (e) {
      log(`${req.method} failed:`, (e as Error).message);
      conn.sendError(req.id, -32000, (e as Error).message);
    }
  }

  private handleNotification(n: NotifMsg): void {
    switch (n.method) {
      case 'notifications/initialized': log('initialized' + (this.mcplEnabled ? ' (MCPL mode)' : ' (MCP mode)')); break;
      case method.FEATURE_SETS_UPDATE: {
        const parsed = parsePolicy(n.params);
        if (!parsed.ok) { log(`featureSets/update (Notification) malformed: ${parsed.error}; ignored`); break; }
        this.grant = narrowGrant(this.grant, parsed.grant, parsed.hadEffectiveCapabilities);
        log(`featureSets/update (Notification) applied as reduction only: grant=[${this.grant.patterns.join(', ')}]`);
        this.syncPush();
        break;
      }
      default: break; // cancelled, progress, ...
    }
  }

  private onPolicyRequest(req: ReqMsg): void {
    const conn = this.conn!;
    const parsed = parsePolicy(req.params);
    if (!parsed.ok) {
      this.grant = EMPTY_GRANT;
      this.policyReady = false;
      log(`featureSets/update rejected as malformed: ${parsed.error}; grant cleared`);
      conn.sendError(req.id, -32602, `Invalid featureSets/update: ${parsed.error}`);
      this.syncPush();
      return;
    }
    this.grant = parsed.grant;
    this.policyReady = true;
    const receipt = buildReceipt(declaredFeatureSets, this.grant);
    log(`featureSets/update applied: grant=[${this.grant.patterns.join(', ')}] mode=${receipt.mode}`);
    for (const note of receipt.notes ?? []) log(`receipt note: ${note}`);
    conn.sendResponse(req.id, receipt);
    this.syncPush();
  }

  // ------------------------------------------------------------------ tools
  private async listTools(): Promise<unknown[]> {
    const r = await this.zerg.call('tools/list', {});
    const tools = (Array.isArray(r?.tools) ? r.tools : []) as Array<Record<string, any>>;
    if (!this.mcplEnabled) return tools;
    return tools.map((t) => {
      if (t.name !== 'zerg_start' || typeof t.description !== 'string') return t;
      const d = POLL_HINT.test(t.description) ? t.description.replace(POLL_HINT, PUSH_HINT) : `${t.description}\n\n${PUSH_HINT}`;
      return { ...t, description: d };
    });
  }

  private async callTool(name: unknown, args: unknown): Promise<ToolResult> {
    const a = (args && typeof args === 'object' && !Array.isArray(args) ? args : {}) as Record<string, unknown>;
    let res: ToolResult;
    try {
      res = await this.zerg.tool(String(name), a);
    } catch (e) {
      return { content: [{ type: 'text', text: `error: ${(e as Error).message}` }], isError: true };
    }
    if (name === 'zerg_start' && !res.isError && res.structuredContent?.run_id) return this.onStarted(res, a);
    return res;
  }

  private onStarted(res: ToolResult, args: Record<string, unknown>): ToolResult {
    const sc = res.structuredContent!;
    const runId = String(sc.run_id);
    const dir = typeof sc.run_dir === 'string' ? sc.run_dir : join(this.opts.runsDir, runId);
    const task = typeof args.task === 'string' && args.task.trim() ? args.task : this.recipeTask(dir);
    this.watch({ runId, task, dir });
    writeMarker(dir, { started: Date.now(), task, pushed: null });
    if (!this.canPush()) return res;
    void this.pushStarted(runId, task, Array.isArray(sc.models) ? sc.models.map(String) : [], sc.max_usd);
    const out = { ...sc, next: PUSH_NEXT };
    return { ...res, content: [{ type: 'text', text: JSON.stringify(out, null, 1) }], structuredContent: out };
  }

  /** The task line of a recipe_path run, from the recipe copy in its run dir. */
  private recipeTask(dir: string): string {
    try {
      const text = readFileSync(join(dir, 'recipe.yaml'), 'utf8');
      const m = /^task:\s*(.*)$/m.exec(text);
      if (!m) return '';
      let v = m[1]!.trim();
      if (/^[>|]/.test(v)) { // block scalar: the next indented line
        const after = text.slice(m.index + m[0].length).split('\n').find((l) => l.trim());
        v = after?.trim() ?? '';
      }
      return v.replace(/^(['"])(.*)\1$/, '$2');
    } catch { return ''; }
  }

  private watch(w: Watched): void {
    if (this.pushed.has(w.runId) || this.queue.has(w.runId)) return;
    this.watched.set(w.runId, w);
  }

  // ------------------------------------------------------------------ run ends
  /** Pick up runs this connector started before a restart whose end was never pushed. */
  private recover(): void {
    if (!this.opts.recoverMs) return;
    let names: string[];
    try { names = readdirSync(this.opts.runsDir); } catch { return; }
    const cutoff = Date.now() - this.opts.recoverMs;
    for (const runId of names) {
      const dir = join(this.opts.runsDir, runId);
      const m = readMarker(dir);
      if (!m) continue;
      if (m.pushed) { this.pushed.add(runId); continue; }
      if (m.started < cutoff) continue;
      this.watch({ runId, task: m.task, dir });
    }
    if (this.watched.size) log(`recovered ${this.watched.size} run(s) whose end was not pushed yet`);
  }

  /** One pass: check watched runs for an end, then try to push what is queued. */
  async tick(): Promise<void> {
    if (this.ticking) return;
    this.ticking = true;
    try {
      for (const w of [...this.watched.values()]) {
        try {
          const end = await this.checkEnd(w);
          if (!end) continue;
          this.watched.delete(w.runId);
          if (this.pushed.has(w.runId) || this.queue.has(w.runId)) continue;
          this.queue.set(w.runId, endMessage(end));
          log(`run ${w.runId} ended (${end.status}); ${this.canPush() ? 'pushing' : 'queued until the host can take it'}`);
        } catch (e) {
          log(`checking run ${w.runId}: ${(e as Error).message}`);
        }
      }
      await this.flush();
    } finally {
      this.ticking = false;
    }
  }

  private async checkEnd(w: Watched): Promise<RunEnd | null> {
    const res = await this.zerg.tool('zerg_status', { run_id: w.runId });
    const text = res.content?.[0]?.text ?? '';
    if (res.isError) {
      if (!existsSync(w.dir)) return { ...emptyEnd(w), status: 'failed', error: text.replace(/^error:\s*/, '') };
      throw new Error(text);
    }
    const st = res.structuredContent ?? {};
    if (!st.done) return null;
    const end: RunEnd = {
      ...emptyEnd(w),
      status: st.status === 'done' ? (st.stopped_by_budget ? 'stopped_by_budget' : 'done') : (st.status === 'failed' ? 'failed' : 'interrupted'),
      cost: Number(st.cost_usd ?? 0), calls: Number(st.calls ?? 0), ideas: Number(st.ideas ?? 0),
      clusterCount: Number(st.clusters ?? 0), errors: Number(st.errors ?? 0) || undefined,
      error: typeof st.error === 'string' ? st.error : undefined,
      budgetReason: typeof st.budget_reason === 'string' && st.budget_reason ? st.budget_reason : undefined,
      backtest: asBacktest(st.backtest),
    };
    if (existsSync(join(w.dir, 'summary.json'))) {
      try {
        const r = await this.zerg.tool('zerg_result', { run_id: w.runId, top: TOP_CLUSTERS });
        const sc = r.structuredContent;
        if (!r.isError && sc) {
          end.final = typeof sc.final === 'string' ? sc.final : '';
          end.clusters = Array.isArray(sc.clusters) ? sc.clusters : [];
          if (typeof sc.cost_usd === 'number') end.cost = sc.cost_usd;
        }
      } catch (e) { log(`zerg_result for ${w.runId}: ${(e as Error).message}`); }
    }
    return end;
  }

  /** Push queued ends, one at a time; an end leaves the queue only once the host has answered. */
  flush(): Promise<void> {
    if (this.flushing) return this.flushing;
    this.flushing = this.doFlush().finally(() => { this.flushing = null; });
    return this.flushing;
  }

  private async doFlush(): Promise<void> {
    if (!this.queue.size || !this.canPush() || this.channelClosed) return;
    if (!this.registered) { await this.register(); if (!this.registered) return; }
    for (const [runId, msg] of [...this.queue]) {
      if (this.pushed.has(runId)) { this.queue.delete(runId); continue; }
      const conn = this.conn;
      if (!conn || conn.isClosed || !this.canPush() || this.channelClosed) return;
      let res: { results?: Array<{ accepted: boolean; reason?: string }> };
      try {
        res = await conn.sendRequest(method.CHANNELS_INCOMING, { messages: [msg] }, 30_000) as typeof res;
      } catch (e) {
        log(`pushing the end of ${runId} failed (${(e as Error).message}); will retry`);
        return;
      }
      // Answered: the host has it, accepted or not. Never send it again.
      this.queue.delete(runId);
      this.pushed.add(runId);
      const dir = join(this.opts.runsDir, runId);
      const m = readMarker(dir);
      writeMarker(dir, { started: m?.started ?? Date.now(), task: m?.task ?? '', pushed: Date.now() });
      const r = res?.results?.[0];
      if (r && !r.accepted) log(`host did not accept the end of ${runId}${r.reason ? `: ${r.reason}` : ''}`);
      else log(`pushed the end of ${runId}`);
    }
  }

  private async pushStarted(runId: string, task: string, models: string[], maxUsd: unknown): Promise<void> {
    try {
      if (!this.registered) await this.register();
      const conn = this.conn;
      if (!this.registered || !conn || conn.isClosed || this.channelClosed) return;
      const msg: Incoming = {
        channelId: CHANNEL_ID, messageId: `${runId}:started`, threadId: runId,
        author: { id: 'zergrush', name: 'zergrush' }, timestamp: new Date().toISOString(),
        content: [{ type: 'text', text: startedText(runId, task, models, maxUsd) }],
        metadata: { runId, status: 'running', task: firstLine(task) },
        tags: ['chat:ambient', 'zergrush:started'],
      };
      await conn.sendRequest(method.CHANNELS_INCOMING, { messages: [msg] }, 30_000);
    } catch (e) {
      log(`started note for ${runId} not pushed: ${(e as Error).message}`);
    }
  }

  // ------------------------------------------------------------------ channel
  private canPush(): boolean {
    return this.mcplEnabled && this.policyReady
      && capabilityGranted(this.grant, 'channels.register') && capabilityGranted(this.grant, 'channels.incoming');
  }

  private descriptor() { return { ...CHANNEL, address: { runsDir: this.opts.runsDir } }; }

  private syncPush(): void {
    if (!this.canPush()) {
      if (this.mcplEnabled && this.policyReady) log('channels.register/channels.incoming not granted: run ends are queued, not pushed');
      return;
    }
    void this.register().then(() => this.flush());
  }

  private register(): Promise<void> {
    if (this.registered) return Promise.resolve();
    if (this.registering) return this.registering;
    this.registering = (async () => {
      const conn = this.conn;
      if (!conn || conn.isClosed || !this.canPush()) return;
      try {
        const res = await conn.sendRequest(method.CHANNELS_REGISTER, { channels: [this.descriptor()] }, 30_000) as
          { results?: Array<{ id: string; accepted: boolean; reason?: string }> };
        this.registered = true;
        for (const r of res?.results ?? []) if (!r.accepted) log(`host refused channel ${r.id}${r.reason ? `: ${r.reason}` : ''}`);
        log(`registered channel ${CHANNEL_ID}`);
      } catch (e) {
        log(`channels/register failed (${(e as Error).message}); will retry`);
      }
    })().finally(() => { this.registering = null; });
    return this.registering;
  }
}

// ------------------------------------------------------------------ helpers

function asBacktest(v: unknown): BacktestBrief | undefined {
  if (!v || typeof v !== 'object') return undefined;
  const b = v as Record<string, unknown>;
  const n = (k: string) => (typeof b[k] === 'number' ? (b[k] as number) : NaN);
  const out = { targets: n('targets'), found_full: n('found_full'), found_partial: n('found_partial'), not_found: n('not_found') };
  return Object.values(out).every(Number.isFinite) ? out : undefined;
}

function emptyEnd(w: Watched): RunEnd {
  return { runId: w.runId, status: 'failed', task: w.task, cost: 0, calls: 0, ideas: 0, clusterCount: 0, clusters: [], final: '' };
}

export function endMessage(e: RunEnd): Incoming {
  return {
    channelId: CHANNEL_ID, messageId: `${e.runId}:end`, threadId: e.runId,
    author: { id: 'zergrush', name: 'zergrush' }, timestamp: new Date().toISOString(),
    content: [{ type: 'text', text: endText(e) }],
    metadata: {
      runId: e.runId, status: e.status as EndStatus, cost: e.cost, ideas: e.ideas, clusters: e.clusterCount,
      calls: e.calls, ...(e.error ? { error: e.error } : {}),
    },
    // RFC-001: hosts wake on chat:addressed; surface:turn asks for a turn of its own.
    tags: ['chat:addressed', 'surface:turn', `zergrush:${e.status}`],
  };
}

function readMarker(dir: string): Marker | null {
  try {
    const m = JSON.parse(readFileSync(join(dir, MARKER), 'utf8'));
    return m && typeof m.started === 'number' ? m : null;
  } catch { return null; }
}

function writeMarker(dir: string, m: Marker): void {
  try {
    if (!statSync(dir).isDirectory()) return;
    writeFileSync(join(dir, MARKER), JSON.stringify(m));
  } catch (e) { log(`cannot write ${MARKER} in ${dir}: ${(e as Error).message}`); }
}
