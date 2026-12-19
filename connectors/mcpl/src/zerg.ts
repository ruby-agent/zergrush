import { spawn, type ChildProcess } from 'node:child_process';
import { createInterface } from 'node:readline';

/** How to start `zergrush mcp`. */
export interface ZergChildOptions {
  bin: string;
  runsDir: string;
  models?: string;
  dryRun?: boolean;
  /** Backoff before restarting a child that died (ms). */
  restartMs: number;
  log: (...a: unknown[]) => void;
}

export interface ToolResult {
  content?: Array<{ type: string; text?: string }>;
  structuredContent?: Record<string, any>;
  isError?: boolean;
}

interface Pending { resolve: (v: any) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }

/**
 * One long-lived `zergrush mcp` child over stdio, spoken to as a plain MCP client.
 * The child owns the runs (each one a thread inside it), so runs keep going for as long as the
 * child lives, whatever the agent does. If the child dies it is restarted; runs that were going
 * inside it then report as interrupted, which the connector pushes like any other end.
 */
export class ZergChild {
  private child: ChildProcess | null = null;
  private nextId = 0;
  private pending = new Map<number, Pending>();
  private ready: Promise<void> | null = null;
  private stopping = false;
  /** Bumped on every (re)start, so callers can tell runs from an earlier child. */
  generation = 0;

  constructor(private readonly opts: ZergChildOptions) {}

  args(): string[] {
    const a = ['mcp', '--runs-dir', this.opts.runsDir];
    if (this.opts.models) a.push('--models', this.opts.models);
    if (this.opts.dryRun) a.push('--dry-run');
    return a;
  }

  /** Start the child if it is not running, and wait for its initialize answer. */
  start(): Promise<void> {
    if (this.ready) return this.ready;
    this.ready = this.spawnAndInit().catch((e) => { this.ready = null; throw e; });
    return this.ready;
  }

  private async spawnAndInit(): Promise<void> {
    this.generation++;
    // The environment (API keys included) goes to the child as is; it is never logged here.
    const child = spawn(this.opts.bin, this.args(), { stdio: ['pipe', 'pipe', 'pipe'], env: process.env });
    this.child = child;
    const spawned = new Promise<void>((resolve, reject) => {
      child.once('spawn', () => resolve());
      child.once('error', (e) => reject(new Error(`cannot start ${this.opts.bin}: ${e.message}`)));
    });
    child.on('error', () => { /* reported through spawned or exit */ });
    createInterface({ input: child.stdout! }).on('line', (line) => this.onLine(line));
    createInterface({ input: child.stderr! }).on('line', (line) => this.opts.log(`zergrush: ${line}`));
    child.once('exit', (code, signal) => {
      if (this.child === child) { this.child = null; this.ready = null; }
      for (const [, p] of this.pending) { clearTimeout(p.timer); p.reject(new Error('zergrush mcp exited')); }
      this.pending.clear();
      if (this.stopping) return;
      this.opts.log(`zergrush mcp exited (${signal ?? code}); restarting in ${this.opts.restartMs}ms`);
      setTimeout(() => { if (!this.stopping) this.start().catch((e) => this.opts.log((e as Error).message)); }, this.opts.restartMs).unref();
    });
    await spawned;
    await this.request('initialize', {
      protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'zergrush-mcpl', version: '0.1.0' },
    }, 30_000);
    this.notify('notifications/initialized');
  }

  private onLine(line: string): void {
    if (!line.trim()) return;
    let msg: any;
    try { msg = JSON.parse(line); } catch { this.opts.log('zergrush mcp wrote a non-JSON line; ignored'); return; }
    if (msg == null || typeof msg !== 'object' || !('id' in msg) || 'method' in msg) return;
    const p = this.pending.get(msg.id);
    if (!p) return;
    this.pending.delete(msg.id);
    clearTimeout(p.timer);
    if (msg.error) p.reject(Object.assign(new Error(String(msg.error.message ?? 'error')), { code: msg.error.code }));
    else p.resolve(msg.result);
  }

  private write(msg: unknown): void {
    const c = this.child;
    if (!c || !c.stdin || c.stdin.destroyed) throw new Error('zergrush mcp is not running');
    c.stdin.write(JSON.stringify(msg) + '\n');
  }

  notify(method: string, params?: unknown): void {
    try { this.write({ jsonrpc: '2.0', method, ...(params ? { params } : {}) }); } catch { /* not running */ }
  }

  request(method: string, params: unknown, timeoutMs = 60_000): Promise<any> {
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error(`zergrush mcp: ${method} timed out`)); }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      try { this.write({ jsonrpc: '2.0', id, method, params }); }
      catch (e) { this.pending.delete(id); clearTimeout(timer); reject(e as Error); }
    });
  }

  /** Start the child if needed, then make one request. */
  async call(method: string, params: unknown, timeoutMs?: number): Promise<any> {
    await this.start();
    return this.request(method, params, timeoutMs);
  }

  tool(name: string, args: Record<string, unknown>): Promise<ToolResult> {
    return this.call('tools/call', { name, arguments: args });
  }

  /** Stop for good: close stdin (the server exits at end of input) and kill it if it lingers. */
  async stop(): Promise<void> {
    this.stopping = true;
    const c = this.child;
    if (!c) return;
    const exited = new Promise<void>((r) => c.once('exit', () => r()));
    c.stdin?.end();
    const t = setTimeout(() => c.kill('SIGKILL'), 2_000);
    await exited;
    clearTimeout(t);
  }
}
