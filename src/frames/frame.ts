// Frames for a terminal JEPA: what a terminal operating system (TOS) and an equipment control system (ECS)
// can see at one instant, laid out on the terminal's geometry, as numbers.
//
// A frame is the "image" of the simulator-as-video idea (vault note 17.70). It has one token per yard block,
// one per berth, one context vector for the whole terminal, and the raw state, fuel and position of every
// machine. The JEPA groups these into tubelets (a block or berth over a few minutes) and learns by predicting
// the embeddings of the parts it is not shown.
//
// LEAKAGE RULE: a frame holds only what a TOS or ECS would log. It never reads the simulator's answer key:
// who a machine waits for (waitingFor, WaitRecord.blocker), state reasons, alarm chains, explain(),
// disruptionLog(), whether a stowage plan is bad, which boxes need restows or have jammed twistlocks, when a
// machine will next break down, or the random streams. Alarms are not inputs either: they are the targets,
// written to the labels. test/frames.test.ts checks this by scrambling those fields and rebuilding the frame.

import type { Terminal } from '../sim/terminal.ts';
import type { Block, EqState, Equipment, Visit } from '../sim/model.ts';

export const EQ_STATES: readonly EqState[] = ['idle', 'driving', 'working', 'waiting', 'broken', 'refuel', 'handover', 'stopped'];
const STATE_INDEX = new Map(EQ_STATES.map((s, i) => [s, i]));

/** An arrival time is announced this long before the vessel's planned arrival; before that only the schedule is known. */
export const ETA_NOTICE_S = 24 * 3600;
/** A forecast from a near-zero rate runs to weeks; it is clipped to this many hours either way. */
export const OVERRUN_CLIP_H = 48;

export const BLOCK_FEATURES = [
  'fill', // boxes in the block / its capacity
  'due_out_6h', // boxes in the block for vessels expected within 6 h (hundreds)
  'due_out_24h', // the same within 24 h (hundreds)
  'trucks_waiting', // trucks standing at this block waiting for an RTG
  'trucks_waiting_min', // minutes those trucks have waited so far (sum, hundreds)
  'rtg_queue', // requests for this block in any RTG's queue
  'rtg_at_block', // the block's RTG is in this block now
  ...EQ_STATES.map((s) => `rtg_${s}`), // the block's RTG state, one-hot (all zero when it has none)
  'rtg_fuel',
  'rtg_mph', // the block's RTG moves per hour over the last 15 min (hundreds)
  'closed', // closed for maintenance (what-if runs only)
] as const;

export const BERTH_FEATURES = [
  'occupied',
  'discharge_left', // hundreds of moves
  'load_left',
  'rate', // vessel moves per hour over the last hour (hundreds)
  'hours_alongside',
  'stay_left_h', // planned stay left, hours (negative when over)
  'overrun_h', // forecast finish minus planned departure, hours, clipped to +-OVERRUN_CLIP_H (0 when no forecast)
  'arrival_delay_h', // how late the vessel arrived
  'qcs', // QCs working this berth now
  ...EQ_STATES.map((s) => `qc_${s}`), // share of those QCs in each state
  'qc_mph', // their mean moves per hour (hundreds)
  'qc_truck_queue', // trucks queued under them
  ...EQ_STATES.map((s) => `truck_${s}`), // share of their trucks in each state
] as const;

export const CONTEXT_FEATURES = [
  'hour_sin',
  'hour_cos',
  'dow_sin',
  'dow_cos',
  'shift_of_day', // 0..1
  'storm', // a storm is blowing now
  'wind', // its wind speed (hundreds of km/h), 0 otherwise
  'gangs_present', // RTG gangs present / ordered this shift
  'drivers_present', // truck drivers present / rostered
  'anchorage', // vessels waiting at anchorage
  'arrivals_6h', // vessels expected within 6 h
  'arrivals_24h',
  'moves_24h', // moves of vessels expected within 24 h (thousands)
  'known_delay_24h', // mean announced delay of those vessels, hours
  'yard_fill',
  ...(['QC', 'TRUCK', 'RTG'] as const).flatMap((k) => EQ_STATES.map((s) => `${k.toLowerCase()}_${s}`)),
] as const;

export interface FrameMeta {
  blocks: { id: string; row: number; col: number; x: number; y: number; length: number; width: number }[];
  berths: { id: string; quay: number; x0: number; x1: number }[];
  equipment: { id: string; kind: string }[];
  bounds: { x0: number; y0: number; x1: number; y1: number };
  features: { block: readonly string[]; berth: readonly string[]; context: readonly string[]; eqStates: readonly EqState[] };
}

export interface Frame {
  t: number;
  /** blocks x BLOCK_FEATURES, row-major */
  block: Float32Array;
  /** berths x BERTH_FEATURES */
  berth: Float32Array;
  context: Float32Array;
  /** per machine (allEquipment order): state index, fuel 0..255, x and y in metres */
  eqState: Uint8Array;
  eqFuel: Uint8Array;
  eqPos: Int16Array;
}

export function frameMeta(sim: Terminal): FrameMeta {
  return {
    blocks: sim.blocks.map((b) => ({ id: b.id, row: b.geom.row, col: b.geom.col, x: b.geom.x0 + b.geom.length / 2, y: b.geom.y0 + b.geom.width / 2, length: b.geom.length, width: b.geom.width })),
    berths: sim.layout.berths.map((b) => ({ id: b.id, quay: b.quay, x0: b.x0, x1: b.x1 })),
    equipment: sim.allEquipment().map((e) => ({ id: e.id, kind: e.kind })),
    bounds: sim.layout.bounds,
    features: { block: BLOCK_FEATURES, berth: BERTH_FEATURES, context: CONTEXT_FEATURES, eqStates: EQ_STATES },
  };
}

/** The arrival time a TOS knows now: the announced ETA within ETA_NOTICE_S of the planned arrival, else the schedule. */
export function knownEta(v: Visit, now: number): number {
  return now >= v.scheduledArrival - ETA_NOTICE_S ? v.eta : v.scheduledArrival;
}

const expected = (v: Visit) => v.state === 'planned' || v.state === 'anchorage' || v.state === 'approaching';

/**
 * Boxes in each block bound for vessels expected within 6 h and 24 h, or alongside now. Costly (every box), so
 * the exporter recomputes it every few minutes and passes the last result in.
 */
export function dueOut(sim: Terminal): Map<Block, [number, number]> {
  const now = sim.now;
  const within = new Map<string, 0 | 1>(); // visit id -> 0: within 6 h (or alongside), 1: within 24 h
  for (const v of sim.visits) {
    if (v.state === 'berthed') within.set(v.id, 0);
    else if (expected(v)) {
      const dt = knownEta(v, now) - now;
      if (dt <= 6 * 3600) within.set(v.id, 0);
      else if (dt <= 24 * 3600) within.set(v.id, 1);
    }
  }
  const out = new Map<Block, [number, number]>();
  for (const b of sim.blocks) out.set(b, [0, 0]);
  for (const c of sim.containers) {
    if (c.loc !== 'yard' || !c.block || !c.to) continue;
    const w = within.get(c.to);
    if (w === undefined) continue;
    const e = out.get(c.block)!;
    if (w === 0) e[0]++;
    e[1]++;
  }
  return out;
}

const oneHot = (dst: Float32Array, at: number, s: EqState) => {
  dst[at + STATE_INDEX.get(s)!] = 1;
};

function shares(dst: Float32Array, at: number, eqs: Equipment[]): void {
  if (!eqs.length) return;
  for (const e of eqs) dst[at + STATE_INDEX.get(e.state)!] += 1 / eqs.length;
}

/** Build the frame for the simulator's current time. `due` is the last result of dueOut (computed now if omitted). */
export function buildFrame(sim: Terminal, due: Map<Block, [number, number]> = dueOut(sim)): Frame {
  const now = sim.now;
  const NB = BLOCK_FEATURES.length;
  const NQ = BERTH_FEATURES.length;
  const block = new Float32Array(sim.blocks.length * NB);
  const berth = new Float32Array(sim.layout.berths.length * NQ);
  const context = new Float32Array(CONTEXT_FEATURES.length);

  // Trucks waiting at each block for an RTG: from the wait's observable facts (where, on what), never its blocker.
  const waiting = new Map<string, { n: number; s: number }>();
  for (const t of sim.trucks) {
    const w = t.openWait;
    if (t.state !== 'waiting' || !w || w.on !== 'RTG' || !w.place) continue;
    const e = waiting.get(w.place) ?? { n: 0, s: 0 };
    e.n++;
    e.s += now - w.start;
    waiting.set(w.place, e);
  }
  const queued = new Map<Block, number>();
  for (const r of sim.rtgs) for (const q of r.queue) queued.set(q.block, (queued.get(q.block) ?? 0) + 1);

  let boxes = 0;
  let capacity = 0;
  sim.blocks.forEach((b, i) => {
    const o = i * NB;
    const n = b.bayCount.reduce((a, x) => a + x, 0);
    const cap = b.geom.bays * b.capacityPerBay;
    boxes += n;
    capacity += cap;
    const d = due.get(b) ?? [0, 0];
    const w = waiting.get(b.id);
    let k = 0;
    block[o + k++] = n / cap;
    block[o + k++] = d[0] / 100;
    block[o + k++] = d[1] / 100;
    block[o + k++] = w?.n ?? 0;
    block[o + k++] = (w?.s ?? 0) / 6000;
    block[o + k++] = queued.get(b) ?? 0;
    const r = b.rtg;
    block[o + k++] = r && r.block === b ? 1 : 0;
    if (r) oneHot(block, o + k, r.state);
    k += EQ_STATES.length;
    block[o + k++] = r ? r.fuel : 0;
    block[o + k++] = r ? sim.movesPerHour(r) / 100 : 0;
    block[o + k++] = sim.cfg.closures.some((c) => c.block === b.id && now >= c.from && now < c.to) ? 1 : 0;
  });

  sim.layout.berths.forEach((g, i) => {
    const o = i * NQ;
    const v = sim.berthOccupant[i] ?? null;
    const qcs = sim.qcs.filter((q) => q.berth === i);
    const trucks = qcs.flatMap((q) => q.trucks);
    let k = 0;
    if (v) {
      const f = sim.vesselForecast(v);
      berth[o + k++] = 1;
      berth[o + k++] = (v.inbound.length - v.dischargeDone) / 100;
      berth[o + k++] = (v.outbound.length - v.loadDone) / 100;
      berth[o + k++] = f.rate / 100;
      berth[o + k++] = v.berthedAt !== null ? (now - v.berthedAt) / 3600 : 0;
      berth[o + k++] = (f.due - now) / 3600;
      berth[o + k++] = f.finish !== null ? Math.max(-OVERRUN_CLIP_H, Math.min(OVERRUN_CLIP_H, (f.finish - f.due) / 3600)) : 0;
      berth[o + k++] = Math.max(0, v.eta - v.scheduledArrival) / 3600;
    } else k += 8;
    berth[o + k++] = qcs.length;
    shares(berth, o + k, qcs);
    k += EQ_STATES.length;
    berth[o + k++] = qcs.length ? qcs.reduce((a, q) => a + sim.movesPerHour(q), 0) / qcs.length / 100 : 0;
    berth[o + k++] = qcs.reduce((a, q) => a + q.truckQueue.length, 0);
    shares(berth, o + k, trucks);
  });

  {
    let k = 0;
    const day = 86400;
    const h = (now % day) / day;
    const dow = (now % (7 * day)) / (7 * day);
    context[k++] = Math.sin(2 * Math.PI * h);
    context[k++] = Math.cos(2 * Math.PI * h);
    context[k++] = Math.sin(2 * Math.PI * dow);
    context[k++] = Math.cos(2 * Math.PI * dow);
    const perDay = Math.max(1, Math.round(24 / sim.cfg.shiftH));
    context[k++] = (Math.floor(now / (sim.cfg.shiftH * 3600)) % perDay) / perDay;
    const storm = sim.stormAt(now);
    context[k++] = storm ? 1 : 0;
    context[k++] = storm ? storm.windKph / 100 : 0;
    const crew = sim.crewLog[sim.crewLog.length - 1];
    context[k++] = crew && crew.gangsOrdered ? crew.gangsPresent / crew.gangsOrdered : 1;
    context[k++] = crew && crew.driversOrdered ? crew.driversPresent / crew.driversOrdered : 1;
    context[k++] = sim.anchorage.length;
    let a6 = 0;
    let a24 = 0;
    let moves = 0;
    let delay = 0;
    for (const v of sim.visits) {
      if (!expected(v)) continue;
      const eta = knownEta(v, now);
      const dt = eta - now;
      if (dt > 24 * 3600) continue;
      if (dt <= 6 * 3600) a6++;
      a24++;
      moves += v.inbound.length + v.outbound.length;
      delay += Math.max(0, eta - v.scheduledArrival);
    }
    context[k++] = a6;
    context[k++] = a24;
    context[k++] = moves / 1000;
    context[k++] = a24 ? delay / a24 / 3600 : 0;
    context[k++] = boxes / capacity;
    for (const kind of ['QC', 'TRUCK', 'RTG'] as const) {
      shares(context, k, kind === 'QC' ? sim.qcs : kind === 'TRUCK' ? sim.trucks : sim.rtgs);
      k += EQ_STATES.length;
    }
  }

  const eqs = sim.allEquipment();
  const eqState = new Uint8Array(eqs.length);
  const eqFuel = new Uint8Array(eqs.length);
  const eqPos = new Int16Array(eqs.length * 2);
  eqs.forEach((e, i) => {
    eqState[i] = STATE_INDEX.get(e.state)!;
    eqFuel[i] = Math.round(Math.max(0, Math.min(1, e.fuel)) * 255);
    const p = sim.posOf(e, now);
    eqPos[2 * i] = Math.round(p.x);
    eqPos[2 * i + 1] = Math.round(p.y);
  });

  return { t: now, block, berth, context, eqState, eqFuel, eqPos };
}

/**
 * The answer key and targets for a run, kept apart from the frames: alarms (the forecasting targets), the
 * disruptions that caused them (for grading root-cause probes), rolled cargo and vessel outcomes.
 */
export function runLabels(sim: Terminal) {
  return {
    alarms: sim.alarms.map((a) => ({ id: a.id, kind: a.kind, target: a.target, severity: a.severity, at: a.at, until: a.until, escalatedAt: a.escalatedAt, block: a.block, quayX: a.quayX, root: a.chain.length ? a.chain[a.chain.length - 1].id : null })),
    disruptions: sim.disruptionLog(),
    rolled: sim.rolledOrders.map((r) => ({ order: r.order.id, from: r.from, to: r.to, at: r.at })),
    visits: sim.visits.map((v) => ({
      id: v.id,
      service: v.service.id,
      scheduledArrival: v.scheduledArrival,
      scheduledDeparture: v.scheduledDeparture,
      eta: v.eta,
      berth: v.berth,
      berthedAt: v.berthedAt,
      departedAt: v.departedAt,
      delayS: v.delayS,
      rolled: v.rolled,
      badPlan: v.badPlan,
      moves: v.inbound.length + v.outbound.length,
    })),
  };
}
