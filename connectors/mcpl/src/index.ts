#!/usr/bin/env node
import { McplConnection } from '@animalabs/mcpl-core';
import { ZergConnector, log, optionsFromEnv } from './connector.js';

async function main(): Promise<void> {
  if (!process.argv.includes('--stdio')) {
    console.error('Usage: zergrush-mcpl --stdio  (env: ZERGRUSH_BIN (default zergrush), ZERGRUSH_RUNS_DIR (default ~/zerg-runs), ZERGRUSH_MODELS, ZERGRUSH_DRY_RUN)');
    process.exit(1);
  }
  const opts = optionsFromEnv();
  log(`starting on stdio; zergrush=${opts.bin}; runs=${opts.runsDir}; models=${opts.models ?? '(none: recipe_path runs only)'}${opts.dryRun ? '; dry run' : ''}`);
  const connector = new ZergConnector(opts);
  const conn = McplConnection.fromStreams(process.stdin, process.stdout);
  const stop = async () => { await connector.stop(); process.exit(0); };
  process.once('SIGTERM', () => void stop());
  process.once('SIGINT', () => void stop());
  await connector.serve(conn);
  await stop();
}
main().catch((e) => { console.error('[zergrush-mcpl] fatal:', e); process.exit(1); });
