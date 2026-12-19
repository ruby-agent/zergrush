import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { chmodSync, existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { McplConnection } from '@animalabs/mcpl-core';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const REPO = join(ROOT, '..', '..');

export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export async function until<T>(what: string, fn: () => T | undefined | false | Promise<T | undefined | false>, within = 20_000): Promise<T> {
  const deadline = Date.now() + within;
  for (;;) {
    const v = await fn();
    if (v) return v;
    assert.ok(Date.now() < deadline, `timed out waiting for ${what}`);
    await sleep(50);
  }
}

/** Fake-provider models file, same shape as the Python MCP tests. */
export const MODELS_YAML = `models:
  - {name: m-claude, family: claude, api: fake, price_in: 1.0, price_out: 5.0}
  - {name: m-gpt, family: gpt, api: fake, price_in: 1.0, price_out: 5.0}
  - {name: m-other, family: other, api: fake, price_in: 1.0, price_out: 5.0}
stages:
  cross: {workers: 2, combos: 2}
  cluster: {model: m-gpt}
  merge: {model: m-gpt}
budget:
  max_usd: 5.0
`;

/** A temp dir with a models file, a runs dir, and a `zergrush` wrapper that runs this checkout. */
export class Workspace {
  readonly dir = mkdtempSync(join(tmpdir(), 'zerg-mcpl-'));
  readonly runsDir = join(this.dir, 'runs');
  readonly models = join(this.dir, 'models.yaml');
  readonly bin = join(this.dir, 'zergrush');
  constructor() {
    writeFileSync(this.models, MODELS_YAML);
    const venvPy = join(REPO, '.venv', 'bin', 'python');
    const py = process.env.ZERGRUSH_TEST_PYTHON || (existsSync(venvPy) ? venvPy : 'python3');
    writeFileSync(this.bin, `#!/bin/sh\nPYTHONPATH='${REPO}' exec '${py}' -m zergrush "$@"\n`);
    chmodSync(this.bin, 0o755);
  }
  destroy() { rmSync(this.dir, { recursive: true, force: true }); }
}

export const FULL_POLICY = {
  effectiveCapabilities: ['tools', 'channels.register', 'channels.incoming'],
  deniedCapabilities: [], enabled: ['zergrush'], disabled: [],
};
export const TOOLS_ONLY = { effectiveCapabilities: ['tools'], deniedCapabilities: [], enabled: ['zergrush'], disabled: [] };

export interface Incoming {
  channelId: string; messageId: string; threadId?: string; author: { id: string; name: string };
  content: Array<{ type: string; text: string }>; metadata: Record<string, any>; tags: string[]; timestamp: string;
}

/** A scripted MCPL host driving the connector over stdio. */
export async function connectorWithHost(ws: Workspace, opts: {
  mcpl?: boolean; policy?: object | null; env?: Record<string, string>; failIncoming?: () => boolean;
} = {}) {
  const { mcpl = true, policy = FULL_POLICY, env = {} } = opts;
  const child = spawn(process.execPath, ['--import', 'tsx', join(ROOT, 'src', 'index.ts'), '--stdio'], {
    cwd: ROOT, stdio: ['pipe', 'pipe', 'pipe'],
    env: {
      ...process.env, ZERGRUSH_BIN: ws.bin, ZERGRUSH_RUNS_DIR: ws.runsDir, ZERGRUSH_MODELS: ws.models,
      ZERGRUSH_POLL_MS: '100', ZERGRUSH_RESTART_MS: '100', ...env,
    },
  });
  let stderr = '';
  child.stderr.on('data', (b) => { stderr += String(b); });
  const exited = new Promise<number | null>((r) => child.once('exit', (code) => r(code)));
  const conn = McplConnection.fromStreams(child.stdout, child.stdin);
  const registers: Array<Array<Record<string, any>>> = [];
  const incoming: Incoming[] = [];
  let refused = 0;
  void (async () => {
    try {
      for (;;) {
        const msg = await conn.nextMessage();
        if (msg.type !== 'request') continue;
        const { id, method, params } = msg.request as { id: any; method: string; params: any };
        if (method === 'channels/register') {
          registers.push(params.channels);
          conn.sendResponse(id, { results: params.channels.map((c: any) => ({ id: c.id, accepted: true })) });
        } else if (method === 'channels/incoming') {
          if (opts.failIncoming?.()) { refused++; conn.sendError(id, -32000, 'host busy'); continue; }
          incoming.push(...params.messages);
          conn.sendResponse(id, { results: params.messages.map((m: Incoming) => ({ messageId: m.messageId, accepted: true, conversationId: 'conv-1' })) });
        } else conn.sendError(id, -32601, 'nope');
      }
    } catch { /* closed */ }
  })();
  const init = await conn.sendRequest('initialize', {
    protocolVersion: '2024-11-05',
    capabilities: mcpl ? { experimental: { mcpl: { version: '0.5', channels: true } } } : {},
    clientInfo: { name: 'test-host', version: '0' },
  }, 20_000) as any;
  conn.sendNotification('notifications/initialized');
  let receipt: unknown;
  if (mcpl && policy) receipt = await conn.sendRequest('featureSets/update', policy, 10_000);
  const tool = async (name: string, args: Record<string, unknown> = {}) =>
    (await conn.sendRequest('tools/call', { name, arguments: args }, 30_000)) as { content: Array<{ text: string }>; structuredContent?: any; isError?: boolean };
  return {
    init, receipt, registers, incoming, tool, conn, exited, stderr: () => stderr, refused: () => refused,
    request: (m: string, p: unknown) => conn.sendRequest(m, p, 20_000),
    /** Close stdin like a host shutting down, and wait for the connector to exit. */
    close: async () => { conn.close(); child.stdin.end(); const t = setTimeout(() => child.kill('SIGKILL'), 5_000); await exited; clearTimeout(t); },
  };
}
export type Host = Awaited<ReturnType<typeof connectorWithHost>>;
