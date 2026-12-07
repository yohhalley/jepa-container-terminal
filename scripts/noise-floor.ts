// Noise floor (experiment E2 of vault note 17.70): how much of a shift's or a day's performance is luck?
//
// For each scenario and disruption seed D (the week: plan, breakdowns, storms, late vessels, bad stowage plans), the
// week is replayed with R operational-luck seeds (opsSeed: handling times, slot choices, routing jitter; see
// streams.ts). For every shift and every day, and each KPI K, the variance splits into
//   noise  = E_D[ Var_ops(K | D, window) ]      luck: no forecast can predict it
//   signal = Var_D( E_ops[K | D, window] )      caused by the week's state: a forecast can
// R2max = 1 - noise / Var(K) is the best R^2 any forecast of K can reach, and a window's slowdown is "signal" when
// its replay mean is further than 2 sigma_noise(D) from the average of all weeks for that window.
//
// Usage: node --experimental-strip-types --no-warnings scripts/noise-floor.ts [seeds=20] [replays=8] [days=7] [out=docs/noise-floor.json] [scenarios=grounded,overlap,heavy] [jobs=4]
// The first day is warm-up (the yard and berths fill from an empty start) and is left out.
import { writeFileSync } from 'node:fs';
import { execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { Terminal } from '../src/sim/terminal.ts';
import { scenarioConfig } from '../src/sim/scenarios.ts';

export const KPIS = ['moves', 'moves_per_qc_h', 'truck_wait_h', 'qc_wait_h', 'vessel_overrun_h', 'rolled_boxes'] as const;
type Kpi = (typeof KPIS)[number];
type Row = Record<Kpi, number>;

/** KPIs of one finished run, per window [a, b). */
export function kpis(sim: Terminal, windows: [number, number][]): Row[] {
  const overlap = (s: number, e: number, a: number, b: number) => Math.max(0, Math.min(e, b) - Math.max(s, a));
  const end = sim.now;
  return windows.map(([a, b]) => {
    let moves = 0;
    for (const o of sim.completedOrders) if (o.completed! >= a && o.completed! < b) moves++;
    let truckWait = 0;
    let qcWait = 0;
    for (const w of sim.waits) {
      const d = overlap(w.start, w.end ?? end, a, b);
      if (!d) continue;
      if (w.eq.kind === 'TRUCK') truckWait += d;
      else if (w.eq.kind === 'QC') qcWait += d;
    }
    // QC-hours spent working a vessel: time each QC was not idle, from its state history.
    let qcBusy = 0;
    for (const q of sim.qcs) for (const s of sim.eqStates.get(q.id) ?? []) if (s.state !== 'idle') qcBusy += overlap(s.start, s.end ?? end, a, b);
    let overrun = 0;
    for (const v of sim.visits) {
      if (v.departedAt === null || v.departedAt < a || v.departedAt >= b || v.berthedAt === null) continue;
      overrun += Math.max(0, v.departedAt - (v.berthedAt + v.scheduledDeparture - v.scheduledArrival));
    }
    let rolled = 0;
    for (const r of sim.rolledOrders) if (r.at >= a && r.at < b) rolled++;
    return {
      moves,
      moves_per_qc_h: qcBusy > 0 ? moves / (qcBusy / 3600) : 0,
      truck_wait_h: truckWait / 3600,
      qc_wait_h: qcWait / 3600,
      vessel_overrun_h: overrun / 3600,
      rolled_boxes: rolled,
    };
  });
}

export function windowsOf(days: number, shiftH: number): { shift: [number, number][]; day: [number, number][] } {
  const shift: [number, number][] = [];
  const day: [number, number][] = [];
  for (let t = 86400; t + shiftH * 3600 <= days * 86400; t += shiftH * 3600) shift.push([t, t + shiftH * 3600]);
  for (let t = 86400; t + 86400 <= days * 86400; t += 86400) day.push([t, t + 86400]);
  return { shift, day };
}

/** One week, one luck seed: KPIs per shift and per day. */
export function runOne(scenario: string, seed: number, ops: number, days: number) {
  const sim = new Terminal({ ...scenarioConfig(scenario, seed, 2), opsSeed: ops });
  sim.advanceTo(days * 86400);
  const w = windowsOf(days, sim.cfg.shiftH);
  return { shift: kpis(sim, w.shift), day: kpis(sim, w.day) };
}

const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / xs.length;
const variance = (xs: number[]) => {
  const m = mean(xs);
  return xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1);
};

/**
 * values[d][r][w]: KPI for disruption seed d, luck seed r, window w. Returns the decomposition. "Total" is the
 * variance over all (d, r, w); noise the mean within-(d, w) variance over r; signal what is left. Detectable: share of
 * (d, w) whose replay mean is more than 2 sigma_noise(d, w) from the mean over d of that window.
 */
export function decompose(values: number[][][]) {
  const D = values.length;
  const W = values[0][0].length;
  const all: number[] = values.flat(2);
  const total = variance(all);
  const noiseCells: number[] = [];
  const meanDW: number[][] = [];
  for (let d = 0; d < D; d++) {
    meanDW.push([]);
    for (let w = 0; w < W; w++) {
      const xs = values[d].map((r) => r[w]);
      noiseCells.push(variance(xs));
      meanDW[d].push(mean(xs));
    }
  }
  const noise = mean(noiseCells);
  let detectable = 0;
  let cells = 0;
  for (let w = 0; w < W; w++) {
    const m = mean(meanDW.map((row) => row[w]));
    for (let d = 0; d < D; d++) {
      const sd = Math.sqrt(variance(values[d].map((r) => r[w])));
      cells++;
      if (Math.abs(meanDW[d][w] - m) > 2 * sd) detectable++;
    }
  }
  return {
    mean: mean(all),
    sdTotal: Math.sqrt(total),
    sdNoise: Math.sqrt(noise),
    noiseShare: total > 0 ? noise / total : 0,
    r2max: total > 0 ? 1 - noise / total : 1,
    detectable: detectable / cells,
  };
}

// ---------- CLI ----------
const ONE = process.argv[2] === '--one';
if (ONE) {
  const [scenario, seed, replays, days] = process.argv.slice(3);
  const runs = [];
  for (let r = 0; r < Number(replays); r++) runs.push(runOne(scenario, Number(seed), r, Number(days)));
  process.stdout.write(JSON.stringify(runs));
} else if (import.meta.url === `file://${process.argv[1]}`) {
  const SEEDS = Number(process.argv[2] ?? 20);
  const REPLAYS = Number(process.argv[3] ?? 8);
  const DAYS = Number(process.argv[4] ?? 7);
  const OUT = process.argv[5] ?? 'docs/noise-floor.json';
  const SCENARIOS = (process.argv[6] ?? 'grounded,overlap,heavy').split(',');
  const JOBS = Number(process.argv[7] ?? 4);
  const self = fileURLToPath(import.meta.url);
  const jobs: { scenario: string; seed: number }[] = [];
  for (const scenario of SCENARIOS) for (let seed = 1; seed <= SEEDS; seed++) jobs.push({ scenario, seed });
  const results = new Map<string, ReturnType<typeof runOne>[]>();
  const t0 = performance.now();
  let next = 0;
  const worker = async () => {
    while (next < jobs.length) {
      const j = jobs[next++];
      const out = await new Promise<string>((res, rej) =>
        execFile(process.execPath, ['--experimental-strip-types', '--no-warnings', self, '--one', j.scenario, String(j.seed), String(REPLAYS), String(DAYS)], { maxBuffer: 1 << 28 }, (e, so) => (e ? rej(e) : res(so))),
      );
      results.set(`${j.scenario}/${j.seed}`, JSON.parse(out));
      process.stderr.write(`\r${results.size}/${jobs.length} weeks (${REPLAYS} replays each), ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    }
  };
  await Promise.all(Array.from({ length: JOBS }, worker));
  process.stderr.write('\n');

  const report: any = { seeds: SEEDS, replays: REPLAYS, days: DAYS, warmupDays: 1, kpis: KPIS, scenarios: {} };
  const lines: string[] = [];
  for (const scenario of SCENARIOS) {
    report.scenarios[scenario] = {};
    for (const level of ['shift', 'day'] as const) {
      report.scenarios[scenario][level] = {};
      for (const k of KPIS) {
        const values = Array.from({ length: SEEDS }, (_, i) => results.get(`${scenario}/${i + 1}`)!.map((run) => run[level].map((row) => row[k])));
        const r = decompose(values);
        report.scenarios[scenario][level][k] = r;
        lines.push(`| ${scenario} | ${level} | ${k} | ${r.mean.toFixed(1)} | ${r.sdTotal.toFixed(1)} | ${r.sdNoise.toFixed(1)} | ${(100 * r.noiseShare).toFixed(0)}% | ${r.r2max.toFixed(2)} | ${(100 * r.detectable).toFixed(0)}% |`);
      }
    }
  }
  writeFileSync(OUT, JSON.stringify(report, null, 1));
  console.log('| Scenario | Window | KPI | Mean | SD total | SD noise | Noise share | R2 max | Detectable |');
  console.log('|---|---|---|---|---|---|---|---|---|');
  for (const l of lines) console.log(l);
  console.log(`\n${jobs.length * REPLAYS} runs in ${((performance.now() - t0) / 1000).toFixed(0)} s -> ${OUT}`);
}
