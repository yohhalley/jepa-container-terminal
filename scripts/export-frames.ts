// Frame exporter (experiment E1 of vault note 17.70): run the simulator headless and write one frame a minute,
// for training a terminal JEPA on the GPU server.
//
// Usage:
//   node --experimental-strip-types --no-warnings scripts/export-frames.ts [seeds=20] [days=7] [firstSeed=1] [out=data/frames] [scenarios=grounded,overlap,heavy] [stepS=60]
//
// For each scenario and seed it writes:
//   <out>/<scenario>/s<seed>/frames/   inputs only (what a TOS and ECS log); see src/frames/frame.ts
//     meta.json        shapes, feature names, block and berth geometry, equipment ids
//     t.i32            frame times (s)                         [T]
//     block.f32        block tokens                            [T, blocks, block features]
//     berth.f32        berth tokens                            [T, berths, berth features]
//     context.f32      terminal-wide context                   [T, context features]
//     eq_state.u8      machine state index (meta.features.eqStates)  [T, machines]
//     eq_fuel.u8       machine fuel, 0..255                    [T, machines]
//     eq_pos.i16       machine x, y in metres                  [T, machines, 2]
//   <out>/<scenario>/s<seed>/labels/labels.json   answer key and targets: never fed to the JEPA
//   <out>/<scenario>/s<seed>/labels/kpi.f32       per frame: cumulative moves, cumulative rolled boxes, trucks
//                                                  waiting, QCs waiting [T, 4] (targets for forecasting probes)
//   <out>/index.json  the runs written
// All arrays are little-endian, row-major; python/terminal_frames.py loads them with numpy.
import { mkdirSync, writeFileSync, createWriteStream, type WriteStream } from 'node:fs';
import { join } from 'node:path';
import { Terminal } from '../src/sim/terminal.ts';
import { scenarioConfig } from '../src/sim/scenarios.ts';
import { buildFrame, dueOut, frameMeta, runLabels } from '../src/frames/frame.ts';

const SEEDS = Number(process.argv[2] ?? 20);
const DAYS = Number(process.argv[3] ?? 7);
const FIRST = Number(process.argv[4] ?? 1);
const OUT = process.argv[5] ?? 'data/frames';
const SCENARIOS = (process.argv[6] ?? 'grounded,overlap,heavy').split(',');
const STEP = Number(process.argv[7] ?? 60);
/** Boxes due out per block are recounted this often (every box in the yard), not every frame. */
const DUE_EVERY_S = 300;
/** Frames are buffered and flushed in chunks of this many. */
const CHUNK = 240;

function writer(path: string): { push: (a: ArrayBufferView) => void; end: () => Promise<void> } {
  const s: WriteStream = createWriteStream(path);
  let parts: Buffer[] = [];
  const flush = () => {
    if (parts.length) s.write(Buffer.concat(parts));
    parts = [];
  };
  return {
    push: (a) => {
      parts.push(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
      if (parts.length >= CHUNK) flush();
    },
    end: () =>
      new Promise((res, rej) => {
        flush();
        s.end((e?: Error | null) => (e ? rej(e) : res()));
      }),
  };
}

export async function exportRun(scenario: string, seed: number, days: number, out: string, step = STEP) {
  const sim = new Terminal(scenarioConfig(scenario, seed, 2));
  const dir = join(out, scenario, `s${seed}`);
  mkdirSync(join(dir, 'frames'), { recursive: true });
  mkdirSync(join(dir, 'labels'), { recursive: true });
  const files = ['t.i32', 'block.f32', 'berth.f32', 'context.f32', 'eq_state.u8', 'eq_fuel.u8', 'eq_pos.i16'];
  const w = Object.fromEntries(files.map((f) => [f, writer(join(dir, 'frames', f))]));
  const kpi = writer(join(dir, 'labels', 'kpi.f32'));
  const meta = frameMeta(sim);
  const end = days * 86400;
  let due = dueOut(sim);
  let dueAt = 0;
  let T = 0;
  for (let t = 0; t < end; t += step) {
    sim.advanceTo(t);
    if (t - dueAt >= DUE_EVERY_S) {
      due = dueOut(sim);
      dueAt = t;
    }
    const f = buildFrame(sim, due);
    w['t.i32'].push(new Int32Array([t]));
    w['block.f32'].push(f.block);
    w['berth.f32'].push(f.berth);
    w['context.f32'].push(f.context);
    w['eq_state.u8'].push(f.eqState);
    w['eq_fuel.u8'].push(f.eqFuel);
    w['eq_pos.i16'].push(f.eqPos);
    kpi.push(new Float32Array([sim.completedOrders.length, sim.rolledOrders.length, sim.trucks.filter((x) => x.state === 'waiting').length, sim.qcs.filter((x) => x.state === 'waiting').length]));
    T++;
  }
  await Promise.all([...Object.values(w).map((x) => x.end()), kpi.end()]);
  const shapes = {
    't.i32': [T],
    'block.f32': [T, meta.blocks.length, meta.features.block.length],
    'berth.f32': [T, meta.berths.length, meta.features.berth.length],
    'context.f32': [T, meta.features.context.length],
    'eq_state.u8': [T, meta.equipment.length],
    'eq_fuel.u8': [T, meta.equipment.length],
    'eq_pos.i16': [T, meta.equipment.length, 2],
  };
  writeFileSync(join(dir, 'frames', 'meta.json'), JSON.stringify({ scenario, seed, days, stepS: step, dueEveryS: DUE_EVERY_S, frames: T, shapes, ...meta }, null, 1));
  writeFileSync(join(dir, 'labels', 'labels.json'), JSON.stringify({ scenario, seed, days, end: sim.now, kpi: ['cum_moves', 'cum_rolled', 'trucks_waiting', 'qcs_waiting'], ...runLabels(sim) }));
  return { scenario, seed, frames: T, alarms: sim.alarms.length, dir };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const runs = [];
  const t0 = performance.now();
  for (const scenario of SCENARIOS) {
    for (let seed = FIRST; seed < FIRST + SEEDS; seed++) {
      const r0 = performance.now();
      const r = await exportRun(scenario, seed, DAYS, OUT);
      runs.push(r);
      console.log(`${scenario} seed ${seed}: ${r.frames} frames, ${r.alarms} alarms, ${((performance.now() - r0) / 1000).toFixed(1)} s`);
    }
  }
  mkdirSync(OUT, { recursive: true });
  writeFileSync(join(OUT, 'index.json'), JSON.stringify({ days: DAYS, stepS: STEP, runs }, null, 1));
  console.log(`${runs.length} runs, ${runs.reduce((a, r) => a + r.frames, 0)} frames in ${((performance.now() - t0) / 1000).toFixed(0)} s -> ${OUT}`);
}
