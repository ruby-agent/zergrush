/** Plain-text messages pushed on zerg:runs. Pure functions, so they are easy to test. */

export interface ClusterRow {
  id?: string; title?: string; size?: number; angles?: unknown[]; families?: unknown[];
  rank_score?: number; critic_mean?: number | null;
}

/** The backtest numbers zerg_status reports for a run with a truth file. */
export interface BacktestBrief {
  targets: number; found_full: number; found_partial: number; not_found: number;
  recall_full?: number; recall_partial?: number;
}

export type EndStatus = 'done' | 'stopped_by_budget' | 'failed' | 'interrupted';

export interface RunEnd {
  runId: string;
  status: EndStatus;
  task: string;
  cost: number;
  calls: number;
  ideas: number;
  clusterCount: number;
  clusters: ClusterRow[];
  final: string;
  error?: string;
  budgetReason?: string;
  errors?: number;
  backtest?: BacktestBrief;
}

export const FINAL_CHARS = 1500;
export const TOP_CLUSTERS = 5;

export function firstLine(text: string, max = 160): string {
  const line = (text.split('\n').find((l) => l.trim()) ?? '').trim().replace(/\s+/g, ' ');
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

const usd = (n: number) => `$${(Number.isFinite(n) ? n : 0).toFixed(4)}`;
const len = (v: unknown) => (Array.isArray(v) ? v.length : 0);

export function startedText(runId: string, task: string, models: string[], maxUsd: unknown): string {
  const budget = typeof maxUsd === 'number' ? `, budget $${maxUsd}` : '';
  return `zergrush run started: ${firstLine(task) || '(recipe)'}\n`
    + `run_id ${runId}; ${models.length} models${budget}. The result is pushed here when the run ends.`;
}

const STATUS_WORDS: Record<EndStatus, string> = {
  done: 'done',
  stopped_by_budget: 'stopped by budget (partial results)',
  failed: 'failed',
  interrupted: 'interrupted',
};

const pct = (n: number, of: number) => (of ? ` (${Math.round((100 * n) / of)}%)` : '');

/** One line: recall (full/partial) and how many targets nobody found. */
export function backtestLine(b: BacktestBrief): string {
  const never = `${b.not_found} target${b.not_found === 1 ? '' : 's'} never found`;
  return `Backtest: recall ${b.found_full}/${b.targets} full${pct(b.found_full, b.targets)}, `
    + `${b.found_partial}/${b.targets} partial${pct(b.found_partial, b.targets)}; ${never}.`;
}

export function endText(e: RunEnd): string {
  const out: string[] = [];
  out.push(`zergrush run ${STATUS_WORDS[e.status]}: ${firstLine(e.task) || '(recipe)'}`);
  let stats = `${usd(e.cost)}, ${e.calls} calls, ${e.ideas} ideas, ${e.clusterCount} clusters`;
  if (e.errors) stats += `, ${e.errors} failed calls`;
  out.push(stats + '.');
  if (e.backtest) out.push(backtestLine(e.backtest));
  if (e.budgetReason) out.push(`Budget: ${e.budgetReason}`);
  if (e.error) out.push(`Error: ${e.error}`);
  if (e.clusters.length) {
    out.push('', `Top ${Math.min(TOP_CLUSTERS, e.clusters.length)} clusters (size, angles x families, critic):`);
    e.clusters.slice(0, TOP_CLUSTERS).forEach((c, i) => {
      const critic = typeof c.critic_mean === 'number' ? c.critic_mean.toFixed(1) : '–';
      out.push(`${i + 1}. [${c.id ?? '?'}] ${firstLine(String(c.title ?? ''), 120)} (${c.size ?? 0}, ${len(c.angles)}x${len(c.families)}, ${critic})`);
    });
  }
  const final = e.final.trim();
  if (final) {
    out.push('', 'Final answer:', final.length > FINAL_CHARS ? `${final.slice(0, FINAL_CHARS).trimEnd()}…` : final);
  }
  out.push('', `run_id ${e.runId}. Call zerg_result with this run_id for the full answer and the cluster table.`);
  return out.join('\n');
}
