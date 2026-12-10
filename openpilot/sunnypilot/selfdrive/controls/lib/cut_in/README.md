# Cut-In Assist (alpha)

Slows down earlier for cars entering your lane. Needs sunnypilot Longitudinal Control.

## How it works

1. **Find cars beside you.** Uses radar tracks if your car sends them. On radarless cars (Ioniq 6 HDA2), it uses the model's predicted future leads (`leadsV3[1]`, `leadsV3[2]`).
2. **Motion cue.** Tracks each car's sideways speed relative to our planned path. It works out the *time to entry*: how long until the car's near side crosses our lane line.
3. **Blinker cue** (`CutInBlinkerVision`). Projects each car onto the road camera and measures red/amber light on its left and right sides. A side counts as flashing when its brightness pulses at 0.75–2.6 Hz *and* repeats one period later. Hazards (both sides in sync) are ignored.
4. **Response.**
   - **PREDICTED** (moving toward our line, entry ≤ 2.0 s, or ≤ 3.5 s with a blinker): lift / brake lightly, capped at −1.5 m/s². Many of these abort, so we only cover the brake like a human would.
   - **COMMITTED** (near side ≥ 0.3 m over our line, not leaving): the car goes to the MPC as `leadTwo`, so normal follow-distance braking handles it.
   - **INTENT** (blinker toward us, not moving yet): gentle ease-off to open a ~1 s gap. Capped at −1.0 m/s². Skipped if the car is faster than us or our own blinker is on.

## Real-data results (comma2k19 highway radar, `sunnypilot/tools/cut_in_eval`)

Tuned on 4 h (two cars), tested on 3.1 h of a third car it never saw:

| | Tuning set | Held-out car |
|---|---|---|
| Cut-ins within 55 m caught | 80% | 87% |
| Reaction before car is fully in our lane (median) | 1.7 s | 1.8 s |
| False braking per hour | 0 | 0 |
| Small false lifts per hour (≤ −0.5 m/s², ~1 s) | 13 | 13 |

Blinker detector on real dashcam video:
- **Cut-in cars:** 33% flagged on the side facing us, 0% on the wrong side.
- **Steady neighbours:** 0–3% flagged.

Lessons from real radar:
- It reports a car's nearest corner, not its center.
- Lateral noise grows with distance.
- Passing a car makes its reflection point slide along the body.
- Track slots get reused for different cars.

## Toggles

- `CutInAssist`: Settings → Cruise → Cut-In Assist (Alpha)
- `CutInBlinkerVision`: Settings → Cruise → Cut-In Assist: Read Other Cars' Blinkers

## Debugging

Publishes `cutInStateSP` at 20 Hz (logged). Plot `state`, `timeToEntry`, `blinkerProb`, `yieldAccel`, `virtualLeadDRel` in PlotJuggler next to `longitudinalPlan.aTarget`. Every state change is also logged as `cut_in_state` in swaglog.

## Known limits

- The narrow road camera can't see cars closer than ~8 m in the next lane, so blinker reading only works farther out. Motion detection still works up close.
- Some cars use red rear signals. The detector reads brightness pulses, not color, so these still work. Strong flicker (LED PWM, sun through trees) can rarely look like a blinker. The planner also requires the car to be close to our lane and the cue to persist for 0.3 s.
- Tune in `cut_in_predictor.py` (thresholds at the top) and `blinker_detector.py`.

Tests: `pytest sunnypilot/selfdrive/controls/lib/tests/test_cut_in.py`
