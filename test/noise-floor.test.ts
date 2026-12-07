// The noise-floor decomposition (scripts/noise-floor.ts) on synthetic data with a known answer, and one real replay:
// the same week with another luck seed keeps its disruptions but not its exact numbers.
import assert from 'node:assert/strict';
import { decompose, runOne } from '../scripts/noise-floor.ts';
import { Terminal } from '../src/sim/terminal.ts';
import { scenarioConfig } from '../src/sim/scenarios.ts';

// K = signal(d, w) + noise: signal SD 3, noise SD 1 -> noise share about 0.1.
let s = 1;
const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
const gauss = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
const signal = Array.from({ length: 40 }, () => Array.from({ length: 10 }, () => 3 * gauss()));
const values = signal.map((row) => Array.from({ length: 30 }, () => row.map((x) => x + gauss())));
const r = decompose(values);
assert.ok(Math.abs(r.sdNoise - 1) < 0.1, `noise SD ${r.sdNoise}`);
assert.ok(Math.abs(r.noiseShare - 0.1) < 0.04, `noise share ${r.noiseShare}`);
assert.ok(r.r2max > 0.85 && r.r2max < 0.95);

// Replays: same disruptions (breakdowns are drawn per machine from their own streams), different operations.
const a = new Terminal({ ...scenarioConfig('heavy', 5, 2), opsSeed: 0 });
const b = new Terminal({ ...scenarioConfig('heavy', 5, 2), opsSeed: 1 });
a.advanceTo(2 * 86400);
b.advanceTo(2 * 86400);
assert.deepEqual(a.storms.map((x) => x.start), b.storms.map((x) => x.start), 'same storms');
assert.deepEqual(a.visits.map((v) => v.eta), b.visits.map((v) => v.eta), 'same vessel arrivals');
assert.deepEqual(a.visits.map((v) => v.badPlan), b.visits.map((v) => v.badPlan), 'same stowage plans');
const ka = runOne('grounded', 2, 0, 2).shift;
const kb = runOne('grounded', 2, 1, 2).shift;
assert.notDeepEqual(ka, kb, 'operational luck changes the numbers');
console.log(`noise floor: synthetic noise share ${r.noiseShare.toFixed(3)} (0.1 expected); replays keep disruptions, change operations`);

// Fork: identical up to the fork time, a different future after it.
{
  const base = scenarioConfig('heavy', 4, 2);
  const at = 2 * 86400;
  const x = new Terminal(base);
  const y = new Terminal({ ...base, fork: { at, id: 1 } });
  x.advanceTo(at - 1);
  y.advanceTo(at - 1);
  assert.equal(x.completedOrders.length, y.completedOrders.length, 'same run before the fork');
  assert.deepEqual(x.allEquipment().map((e) => e.state), y.allEquipment().map((e) => e.state));
  x.advanceTo(at + 86400);
  y.advanceTo(at + 86400);
  const after = (s: Terminal) => s.equipmentEvents.filter((e) => e.kind === 'breakdown' && e.start > at).map((e) => `${e.eq.id}@${e.start}`);
  assert.notDeepEqual(after(x), after(y), 'fresh breakdowns after the fork');
  console.log('fork: same run before, different disruptions after');
}
