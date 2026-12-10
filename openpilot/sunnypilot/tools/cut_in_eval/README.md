# Cut-In Assist replay tests

Replays real highway driving from [comma2k19](https://huggingface.co/datasets/commaai/comma2k19) (MIT license) through `CutInPredictor`. It scores the predictor against what nearby cars actually did a few seconds later.

```bash
pip install pyarrow pandas remotezip opencv-python
export CUT_IN_DATA=~/cut_in_data && mkdir -p $CUT_IN_DATA/holdout $CUT_IN_DATA/video

# 1 h demo slice (tuning set) -> downloads ~230 MB of parquet into $CUT_IN_DATA/c2k19 first
python c2k19_replay.py $CUT_IN_DATA/c2k19
# held-out cars: pulls only the radar/speed/gyro/CAN files out of the 9 GB chunk zips (~6 min each)
python fetch_holdout.py Chunk_6 206 && python fetch_holdout.py Chunk_9 206
python eval_holdout.py $CUT_IN_DATA/holdout/Chunk_6.pkl $CUT_IN_DATA/holdout/Chunk_9.pkl
# blinker detector on real dashcam video around cut-ins vs steady neighbours
python pick_video_events.py && python video_blinker_eval.py 45
```

How it works:
- **Lane reference:** where our car drove over the next 5 s, standing in for the model's lane lines. When we're nearly stopped, it falls back to plain radar geometry.
- **Ground truth cut-in:** a radar track goes from clearly in the next lane to centered in ours, in 0.6–7 s, and stays there 1 s. Our blinker must be off, so we skip our own lane changes.
- **Partial intrusion:** a car pokes ≥ 0.3 m into our lane, then leaves. Reacting to these is fine, so they don't count as false alarms.
- **False braking:** a reaction with no cut-in or intrusion, where the planner's follow-distance rule would actually brake.

Radar notes, all checked against the video:
- This dataset reports lateral offset with + meaning left.
- Radar reports a car's nearest corner, not its center.
- Radar sometimes reuses a track slot for a different car. Those jumps are ignored.
