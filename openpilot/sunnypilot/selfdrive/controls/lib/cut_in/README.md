# Cut-In Assist (alpha)

Slows down earlier for cars entering your lane. Needs sunnypilot Longitudinal Control.

## How it works

1. **Find cars beside you.** Uses radar tracks if your car sends them. On radarless cars (Ioniq 6 HDA2), it uses the model's predicted future leads (`leadsV3[1]`, `leadsV3[2]`).
2. **Motion cue.** Tracks each car's sideways speed relative to our planned path. It works out the *time to entry*: how long until the car's near side crosses our lane line.
3. **Blinker cue** (`CutInBlinkerVision`). Projects each car onto the road camera and measures red/amber light on its left and right sides. A side counts as flashing when its brightness pulses at 0.75–2.6 Hz *and* repeats one period later. Hazards (both sides in sync) are ignored.
4. **Response.**
   - **COMMITTED** (moving in, time to entry ≤ 1.5 s, or ≤ 2.5 s with a blinker): the car is passed to the MPC as `leadTwo`. It gets 3 m of extra distance per second of remaining entry time, so braking builds smoothly.
   - **INTENT** (blinker toward us, not moving yet): gentle ease-off to open a ~1 s gap. Capped at −1.0 m/s², jerk-limited to 0.8 m/s³. Skipped if the car is faster than us or our own blinker is on.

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
