# Cut-In Assist (alpha) — camera only

Slows down earlier for cars entering your lane. It uses **only the road camera**; radar is never read. It needs sunnypilot Longitudinal Control.

## How it works

The `cutind` process does the camera work. `plannerd` only reads its `cutInStateSP` message.

1. **Find cars.** A YOLOX-nano vehicle detector (Apache-2.0, 3.6 MB) runs on the road camera at ~10 Hz. The road strip is cut into overlapping left/right halves and stacked into one square input, so a single inference covers the whole road at about twice the resolution.
2. **Measure them** (`vision_tracker.py`). The bottom edge of a box is where the tires meet the road. Camera height plus `liveCalibration` pitch/yaw turn that pixel row into a distance.
   - The box's inner edge gives the car's near side directly.
   - Positions are measured relative to the model's planned path, so curves don't look like sideways motion.
   - Speed comes from how the distance changes over 1 s.
3. **Blinkers** (`blinker_detector.py`). The detector measures warm (red/amber) light in each half of the detected box.
   - A side counts as flashing when its brightness pulses at 0.75–2.6 Hz and repeats one period later.
   - Hazards (both sides flashing in sync) are ignored.
   - Color is measured relative to the rest of the box, so it works across cameras.
4. **The driving model's future leads** (`leadsV3[1..2]`) are added too, since they also come from the camera. A box already covering the same car takes priority.
5. **Decide** (`cut_in_predictor.py`).
   - **PREDICTED:** the car is moving toward our line, entering within 2.0 s (3.5 s if it's signalling toward us). The car lifts off / brakes lightly, capped at −1.5 m/s².
   - **COMMITTED:** the car's near side is ≥ 0.3 m over our line and it isn't leaving. It goes to the MPC as `leadTwo`, so normal follow-distance braking handles it.
   - **INTENT:** blinker toward us, no movement yet. The car eases off gently, capped at −1.0 m/s².

## Video test results (comma2k19 dashcam footage, `sunnypilot/tools/cut_in_eval`)

No radar is used anywhere, including the answer key.

- **Tuning set:** car A, 1.1 h of July daytime highway.
- **Test sets:** car A three months later, and car B (a different car, mostly driving at night).

| | Car A, July (tuning) | Car A, Oct–Nov (test) | Car B (test, different car) |
|---|---|---|---|
| Video | 1.07 h | 1.07 h | 0.75 h (11 of 50 clips at night) |
| Cut-ins caught | 19 / 20 | 8 / 10 | 3 / 3 |
| Reaction before car fully in lane (median) | 1.45 s | 1.9 s | 2.25 s |
| Caught cut-ins with blinker spotted | 13 | 6 | 1 |
| False braking per hour | 0 | 0 | 0 |
| Small false lifts per hour (≤ −0.5 m/s², ~1 s) | 11 | 18 | 13 (night clips: 24) |

The test sets hold only 13 cut-ins in total, so treat these as early numbers. The two misses were slow drifts 36–51 m away.

## Toggle

`CutInAssist`: Settings → Cruise → Cut-In Assist (Alpha). On first start, `cutind` downloads the detector (sha256-checked) to `/data/media/0/cut_in/`.

## Debugging

`cutInStateSP` is logged at 20 Hz. Plot `state`, `timeToEntry`, `blinkerProb`, `yieldAccel` and `virtualLeadDRel` next to `longitudinalPlan.aTarget`.

## Known limits / untested

- **Not yet run on a comma device.** On-device inference uses tinygrad's ONNX runner, with onnxruntime as a fallback. Its speed on the comma 4 alongside modeld is unmeasured.
- The narrow road camera misses cars right beside us (closer than ~6–8 m in the next lane). The detector also skips boxes cut off by the image edge.
- At night, the detector sees far fewer cars (mostly only lit, nearby ones).
- Distance assumes flat ground and a 1.22 m camera height.

Tests: `pytest sunnypilot/selfdrive/controls/lib/tests/test_cut_in.py`
