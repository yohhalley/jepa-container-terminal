// Frames for the terminal JEPA (src/frames/frame.ts, scripts/export-frames.ts):
// 1. parity: a frame read back from the exported files equals the frame rebuilt from a fresh run at that time,
//    and agrees with the live state (machine states and positions, boxes in each block);
// 2. leakage: scrambling the simulator's answer key (who waits for whom, state reasons, bad stowage plans,
//    restows and twistlocks, next breakdowns, alarms) leaves the frame unchanged, and frame.ts never names it.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Terminal } from '../src/sim/terminal.ts';
import { scenarioConfig } from '../src/sim/scenarios.ts';
import { BERTH_FEATURES, BLOCK_FEATURES, CONTEXT_FEATURES, EQ_STATES, buildFrame, dueOut, type Frame } from '../src/frames/frame.ts';
import { exportRun } from '../scripts/export-frames.ts';

const SCENARIO = 'heavy';
const SEED = 3;
const out = mkdtempSync(join(tmpdir(), 'frames-'));
try {
  const run = await exportRun(SCENARIO, SEED, 1, out, 60);
  assert.equal(run.frames, 1440);
  const dir = join(out, SCENARIO, `s${SEED}`, 'frames');
  const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'));
  const read = (f: string) => readFileSync(join(dir, f));
  const f32 = (f: string) => { const b = read(f); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
  const times = (() => { const b = read('t.i32'); return new Int32Array(b.buffer, b.byteOffset, b.byteLength / 4); })();
  const block = f32('block.f32');
  const berth = f32('berth.f32');
  const context = f32('context.f32');
  const eqState = read('eq_state.u8');
  const eqFuel = read('eq_fuel.u8');
  const eqPos = (() => { const b = read('eq_pos.i16'); return new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2); })();
  const NB = meta.blocks.length * BLOCK_FEATURES.length;
  const NQ = meta.berths.length * BERTH_FEATURES.length;
  const NC = CONTEXT_FEATURES.length;
  const NE = meta.equipment.length;
  assert.equal(block.length, 1440 * NB);
  assert.equal(berth.length, 1440 * NQ);
  assert.equal(context.length, 1440 * NC);
  assert.ok(block.every(Number.isFinite) && berth.every(Number.isFinite) && context.every(Number.isFinite), 'no NaN or infinity');

  // 1. Parity, at a few times through the day.
  const sim = new Terminal(scenarioConfig(SCENARIO, SEED, 2));
  for (const i of [0, 7, 301, 777, 1439]) {
    const t = times[i];
    assert.equal(t, i * 60);
    const dueAt = Math.floor(t / 300) * 300;
    sim.advanceTo(dueAt);
    const due = dueOut(sim);
    sim.advanceTo(t);
    const f = buildFrame(sim, due);
    assert.deepEqual(f.block, block.slice(i * NB, (i + 1) * NB), `block tokens at ${t}`);
    assert.deepEqual(f.berth, berth.slice(i * NQ, (i + 1) * NQ), `berth tokens at ${t}`);
    assert.deepEqual(f.context, context.slice(i * NC, (i + 1) * NC), `context at ${t}`);
    assert.deepEqual(f.eqState, new Uint8Array(eqState.subarray(i * NE, (i + 1) * NE)), `machine states at ${t}`);
    assert.deepEqual(f.eqFuel, new Uint8Array(eqFuel.subarray(i * NE, (i + 1) * NE)), `fuel at ${t}`);
    assert.deepEqual(f.eqPos, eqPos.slice(i * 2 * NE, (i + 1) * 2 * NE), `positions at ${t}`);

    // Against the live map: every machine's state and position, and the boxes in each block.
    const eqs = sim.allEquipment();
    eqs.forEach((e, k) => {
      assert.equal(EQ_STATES[f.eqState[k]], e.state, `${e.id} state`);
      const p = sim.posOf(e);
      assert.ok(Math.abs(f.eqPos[2 * k] - p.x) <= 0.5 && Math.abs(f.eqPos[2 * k + 1] - p.y) <= 0.5, `${e.id} position`);
    });
    const counts = sim.counts();
    const ctx = (name: string) => f.context[CONTEXT_FEATURES.indexOf(name as any)];
    assert.ok(Math.abs(ctx('truck_waiting') - counts.TRUCK.waiting / sim.trucks.length) < 1e-6, 'trucks waiting');
    assert.ok(Math.abs(ctx('qc_broken') - counts.QC.broken / sim.qcs.length) < 1e-6, 'QCs broken');
    const inYard = new Map<string, number>();
    for (const c of sim.containers) if (c.loc === 'yard' && c.block) inYard.set(c.block.id, (inYard.get(c.block.id) ?? 0) + 1);
    sim.blocks.forEach((b, k) => {
      const fill = f.block[k * BLOCK_FEATURES.length + BLOCK_FEATURES.indexOf('fill')];
      const boxes = inYard.get(b.id) ?? 0;
      // bayCount also counts slots reserved for boxes on their way in, so it is never below the boxes there.
      assert.ok(fill * b.geom.bays * b.capacityPerBay >= boxes - 1e-3, `${b.id} fill covers its boxes`);
      assert.ok(fill <= 1 + 1e-6, `${b.id} fill at most 1`);
    });
  }

  // 2. Leakage: scramble the answer key at an instant and rebuild; the frame must not change.
  const same = (a: Frame, b: Frame) => {
    for (const k of ['block', 'berth', 'context', 'eqState', 'eqFuel', 'eqPos'] as const) assert.deepEqual(a[k], b[k], `frame ${k} depends on the answer key`);
  };
  for (const t of [30 * 3600, 40 * 3600]) {
    sim.advanceTo(t);
    const due = dueOut(sim);
    const before = buildFrame(sim, due);
    const saved: (() => void)[] = [];
    const set = <O extends object, K extends keyof O>(o: O, k: K, v: O[K]) => {
      const old = o[k];
      saved.push(() => (o[k] = old));
      o[k] = v;
    };
    for (const e of sim.allEquipment()) {
      set(e, 'waitingFor', 'SCRAMBLED');
      set(e, 'reason', 'SCRAMBLED');
      set(e, 'nextBreakdownAt', -1);
      if (e.openWait) set(e.openWait, 'blocker', 'SCRAMBLED');
    }
    for (const v of sim.visits) set(v, 'badPlan', !v.badPlan);
    for (const c of sim.containers) {
      set(c, 'restow', c.restow + 3);
      set(c, 'twistlockMin', c.twistlockMin + 5);
    }
    for (const a of sim.alarms) set(a, 'chain', []);
    set(sim, 'alarms', []);
    set(sim, 'equipmentEvents', []);
    const after = buildFrame(sim, dueOut(sim));
    for (const undo of saved.reverse()) undo();
    same(before, after);
  }

  // frame.ts reads none of the answer key's fields (comments aside).
  const src = readFileSync(new URL('../src/frames/frame.ts', import.meta.url), 'utf8')
    .split('\n')
    .map((l) => l.replace(/\/\/.*$/, ''))
    .join('\n')
    .replace(/\/\*[\s\S]*?\*\//g, '');
  const body = src.slice(0, src.indexOf('export function runLabels'));
  for (const name of ['waitingFor', 'blocker', '.reason', 'chain', 'explain(', 'disruptionLog', 'badPlan', 'restow', 'twistlock', 'nextBreakdownAt', 'luck', 'equipmentEvents', 'alarms', 'crewOff'])
    assert.ok(!body.includes(name), `frame.ts reads ${name}`);

  console.log(`frames: ${run.frames} frames, parity at 5 times, answer key scrambled at 2 times without changing a frame`);
} finally {
  rmSync(out, { recursive: true, force: true });
}
