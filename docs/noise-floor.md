# Noise floor (E2)

How much of a shift's or a day's performance is operational luck, and how much comes from the week itself?

`npm run noise-floor` (`scripts/noise-floor.ts 20 8 7`) runs 3 scenarios × 20 weeks, and replays each week 8 times with a different operational-luck seed (`opsSeed`: handling times, slot choices, routing jitter). The replays keep the week's plan, late vessels, storms, stowage plans and breakdown draws (`streams.ts`). Day 1 is warm-up and left out. 480 runs, about 8 minutes on 4 cores.

For each KPI and window, the variance splits into **noise** (the mean variance across replays of the same week and window: luck) and **signal** (the rest: what the week's state causes). **R2 max** = 1 − noise / total is the best R² any forecast can reach. **Detectable** is the share of (week, window) cells whose replay mean is more than 2 noise SDs away from the average of all weeks for that window: a slowdown or speed-up that is not luck.

| Scenario | Window | KPI | Mean | SD total | SD noise | Noise share | R2 max | Detectable |
|---|---|---|---|---|---|---|---|---|
| grounded | shift | moves | 1232.8 | 314.1 | 64.4 | 4% | 0.96 | 70% |
| grounded | shift | moves_per_qc_h | 19.1 | 3.1 | 0.9 | 8% | 0.92 | 54% |
| grounded | shift | truck_wait_h | 178.3 | 46.6 | 10.0 | 5% | 0.95 | 69% |
| grounded | shift | qc_wait_h | 30.1 | 8.9 | 2.5 | 8% | 0.92 | 63% |
| grounded | shift | vessel_overrun_h | 4.2 | 6.4 | 3.6 | 32% | 0.68 | 57% |
| grounded | shift | rolled_boxes | 1.2 | 9.1 | 4.5 | 24% | 0.76 | 85% |
| grounded | day | moves | 4931.4 | 888.9 | 125.8 | 2% | 0.98 | 83% |
| grounded | day | moves_per_qc_h | 19.0 | 1.6 | 0.4 | 6% | 0.94 | 64% |
| grounded | day | truck_wait_h | 713.4 | 141.7 | 18.8 | 2% | 0.98 | 78% |
| grounded | day | qc_wait_h | 120.5 | 25.3 | 4.8 | 4% | 0.96 | 75% |
| grounded | day | vessel_overrun_h | 17.0 | 11.6 | 3.7 | 10% | 0.90 | 58% |
| grounded | day | rolled_boxes | 4.8 | 18.0 | 3.7 | 4% | 0.96 | 84% |
| overlap | shift | moves | 1419.5 | 277.9 | 63.5 | 5% | 0.95 | 62% |
| overlap | shift | moves_per_qc_h | 18.4 | 3.2 | 0.7 | 5% | 0.95 | 62% |
| overlap | shift | truck_wait_h | 216.7 | 35.7 | 8.3 | 5% | 0.95 | 59% |
| overlap | shift | qc_wait_h | 37.0 | 7.2 | 1.8 | 6% | 0.94 | 65% |
| overlap | shift | vessel_overrun_h | 4.7 | 7.6 | 3.8 | 25% | 0.75 | 58% |
| overlap | shift | rolled_boxes | 3.7 | 11.3 | 5.7 | 26% | 0.74 | 66% |
| overlap | day | moves | 5678.1 | 601.5 | 121.4 | 4% | 0.96 | 72% |
| overlap | day | moves_per_qc_h | 18.5 | 1.8 | 0.3 | 4% | 0.96 | 67% |
| overlap | day | truck_wait_h | 866.7 | 95.1 | 15.9 | 3% | 0.97 | 70% |
| overlap | day | qc_wait_h | 148.2 | 17.9 | 3.4 | 4% | 0.96 | 69% |
| overlap | day | vessel_overrun_h | 18.9 | 13.8 | 4.5 | 10% | 0.90 | 55% |
| overlap | day | rolled_boxes | 14.8 | 21.7 | 5.7 | 7% | 0.93 | 72% |
| heavy | shift | moves | 1032.1 | 324.7 | 86.2 | 7% | 0.93 | 60% |
| heavy | shift | moves_per_qc_h | 15.0 | 3.8 | 1.0 | 7% | 0.93 | 51% |
| heavy | shift | truck_wait_h | 199.9 | 49.9 | 13.7 | 8% | 0.92 | 54% |
| heavy | shift | qc_wait_h | 32.5 | 9.8 | 2.9 | 9% | 0.91 | 57% |
| heavy | shift | vessel_overrun_h | 7.1 | 11.5 | 7.4 | 42% | 0.58 | 51% |
| heavy | shift | rolled_boxes | 2.6 | 16.8 | 9.2 | 30% | 0.70 | 81% |
| heavy | day | moves | 4128.2 | 853.2 | 164.7 | 4% | 0.96 | 73% |
| heavy | day | moves_per_qc_h | 15.0 | 2.2 | 0.5 | 6% | 0.94 | 66% |
| heavy | day | truck_wait_h | 799.5 | 144.8 | 28.9 | 4% | 0.96 | 61% |
| heavy | day | qc_wait_h | 129.8 | 26.7 | 6.3 | 6% | 0.94 | 63% |
| heavy | day | vessel_overrun_h | 28.4 | 22.2 | 8.0 | 13% | 0.87 | 57% |
| heavy | day | rolled_boxes | 10.2 | 33.7 | 7.8 | 5% | 0.95 | 86% |

KPIs per window: `moves` completed, `moves_per_qc_h` (moves per QC-hour not idle), `truck_wait_h` and `qc_wait_h` (machine-hours waiting), `vessel_overrun_h` (hours past the planned stay, for vessels leaving in the window), `rolled_boxes` (boxes left behind at a cut-off).

## What it says

- **Throughput and waiting are mostly not luck.** Operational luck explains 2–9 % of the variance of moves, moves per QC-hour, truck waiting and QC waiting, at shift and at day level, in every scenario. A slow shift on these measures is caused by the state of the week (vessel mix, workload, disruptions), so a model that sees that state can in principle call it.
- **Vessel overrun is the noisy one at shift level:** 25–42 % luck (heavy disruption the worst). Over a day it drops to 10–13 %. Rolled boxes behave the same way (24–30 % per shift, 4–7 % per day). Forecast these per day, not per shift.
- **50–85 % of windows are detectably different from an average week**, so most slowdowns are real signal, not noise.

## What it does not say yet

The "signal" share includes disruptions that have not happened yet at forecast time: a crane that breaks two hours into the shift is part of the week D, but nobody can know it at the start of the shift. So R2 max here is an upper bound for a forecast made at the start of the window, and the noise share a lower bound. Measuring the second source needs a fork: run the week to time t, then replay from t with fresh future breakdowns and storms (a new disruption stream after t). That is what `--fork` does, below.

## With unforeseen disruptions: the fork (`--fork`)

`scripts/noise-floor.ts --fork 20 8 7` keeps each week up to a fork time (06:00 on days 2, 4 and 6) and replays what
follows 8 times with everything drawn afresh: breakdowns and repairs, storms, crew turnout and operational luck
(`SimConfig.fork`). The state at the fork is identical; only the future differs. The spread is what nobody can know at
the start of the shift or day, so **R2 max here is the ceiling for a forecast made at that moment** (the E3 target).
1,440 runs, about 22 minutes on 3 cores. Results in `noise-floor-fork.json`.

| Scenario | Window | KPI | Mean | SD total | SD noise | Noise share | R2 max | Detectable |
|---|---|---|---|---|---|---|---|---|
| grounded | shift | moves | 1222.4 | 382.1 | 150.1 | 15% | 0.85 | 50% |
| grounded | shift | moves_per_qc_h | 19.0 | 4.0 | 2.5 | 39% | 0.61 | 38% |
| grounded | shift | truck_wait_h | 176.5 | 43.4 | 16.8 | 15% | 0.85 | 57% |
| grounded | shift | qc_wait_h | 28.5 | 9.1 | 3.4 | 14% | 0.86 | 68% |
| grounded | shift | vessel_overrun_h | 3.0 | 5.1 | 1.8 | 13% | 0.87 | 85% |
| grounded | shift | rolled_boxes | 4.3 | 22.9 | 8.0 | 12% | 0.88 | 97% |
| grounded | day | moves | 4953.3 | 800.5 | 309.2 | 15% | 0.85 | 47% |
| grounded | day | moves_per_qc_h | 18.8 | 1.7 | 1.4 | 68% | 0.32 | 8% |
| grounded | day | truck_wait_h | 731.8 | 141.1 | 51.7 | 13% | 0.87 | 52% |
| grounded | day | qc_wait_h | 122.0 | 25.2 | 7.4 | 9% | 0.91 | 65% |
| grounded | day | vessel_overrun_h | 14.9 | 12.4 | 3.4 | 8% | 0.92 | 53% |
| grounded | day | rolled_boxes | 6.9 | 25.3 | 1.3 | 0% | 1.00 | 90% |
| overlap | shift | moves | 1440.1 | 335.1 | 175.6 | 27% | 0.73 | 50% |
| overlap | shift | moves_per_qc_h | 19.0 | 3.9 | 2.4 | 37% | 0.63 | 45% |
| overlap | shift | truck_wait_h | 213.8 | 41.8 | 18.7 | 20% | 0.80 | 47% |
| overlap | shift | qc_wait_h | 33.4 | 7.9 | 3.9 | 25% | 0.75 | 55% |
| overlap | shift | vessel_overrun_h | 5.4 | 8.3 | 1.6 | 4% | 0.96 | 60% |
| overlap | shift | rolled_boxes | 2.7 | 7.8 | 5.2 | 46% | 0.54 | 60% |
| overlap | day | moves | 5746.5 | 599.9 | 382.9 | 41% | 0.59 | 23% |
| overlap | day | moves_per_qc_h | 18.5 | 1.7 | 1.3 | 55% | 0.45 | 23% |
| overlap | day | truck_wait_h | 881.0 | 79.6 | 44.2 | 31% | 0.69 | 20% |
| overlap | day | qc_wait_h | 146.7 | 16.2 | 8.6 | 28% | 0.72 | 33% |
| overlap | day | vessel_overrun_h | 15.4 | 13.2 | 2.8 | 5% | 0.95 | 62% |
| overlap | day | rolled_boxes | 10.4 | 19.5 | 2.8 | 2% | 0.98 | 83% |
| heavy | shift | moves | 1038.9 | 334.8 | 200.0 | 36% | 0.64 | 32% |
| heavy | shift | moves_per_qc_h | 15.5 | 3.5 | 2.9 | 68% | 0.32 | 22% |
| heavy | shift | truck_wait_h | 187.3 | 51.1 | 23.1 | 20% | 0.80 | 37% |
| heavy | shift | qc_wait_h | 31.2 | 9.3 | 5.3 | 32% | 0.68 | 40% |
| heavy | shift | vessel_overrun_h | 8.1 | 15.9 | 5.3 | 11% | 0.89 | 82% |
| heavy | shift | rolled_boxes | 2.6 | 15.8 | 0.9 | 0% | 1.00 | 97% |
| heavy | day | moves | 4215.8 | 807.2 | 406.6 | 25% | 0.75 | 27% |
| heavy | day | moves_per_qc_h | 15.4 | 2.0 | 1.5 | 59% | 0.41 | 5% |
| heavy | day | truck_wait_h | 780.7 | 130.2 | 56.8 | 19% | 0.81 | 30% |
| heavy | day | qc_wait_h | 129.0 | 22.2 | 10.7 | 23% | 0.77 | 25% |
| heavy | day | vessel_overrun_h | 28.6 | 25.3 | 5.8 | 5% | 0.95 | 58% |
| heavy | day | rolled_boxes | 15.1 | 43.7 | 8.1 | 3% | 0.97 | 88% |

- **Unforeseen disruptions roughly triple the unknowable part.** For moves and waiting it rises from 2–9 % (luck only) to 9–41 %: a forecast at the start of a shift can explain at most 60–90 % of the variation in moves and waiting.
- **Productivity per crane-hour is mostly unpredictable** (37–68 % noise): it depends on breakdowns and storms that have not happened yet. Not a good forecasting target.
- **Vessel overrun and rolled cargo become very predictable** (2–13 % noise, one exception at 46 %): what overruns in the next shift or day is mostly decided by the vessels already alongside and the work left on them.
- **The heavy-disruption and overlap scenarios are the least predictable**, as expected.

Caveat: the total variance here comes from only 3 fork times × 20 weeks per scenario, so treat single numbers as ±0.1.
