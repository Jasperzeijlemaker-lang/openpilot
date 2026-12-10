# Cut-In Assist video tests (camera only)

Runs the full camera pipeline on real dashcam video from [comma2k19](https://huggingface.co/datasets/commaai/comma2k19) (MIT license):

YOLOX-nano vehicle boxes → `VisionTracker` → blinker detector → `CutInPredictor`

No radar is used anywhere, including the answer key.

```bash
pip install numpy pandas remotezip onnxruntime opencv-python
mkdir -p ~/cut_in_data && curl -L -o ~/cut_in_data/yolox_nano.onnx \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
# stage 1 (slow, ~25 s per minute of video): detections + tail-light scores, pulled straight out of the chunk zips
python extract.py Chunk_6 70 ~/cut_in_data/vis_c6     # tuning car
python extract.py Chunk_9 70 ~/cut_in_data/vis_c9     # test car
# stage 2 (fast): score it
python evaluate.py ~/cut_in_data/vis_c9
python sweep.py ~/cut_in_data/vis_c6 '{"MIN_TOWARD_SPEED":[0.3,0.45]}'
```

How it works:
- **Camera mount angle:** found from where the painted lane lines meet on the horizon (`calib.py`). The camera height is checked against the 3.66 m US lane width.
- **Lane reference:** where our car drove over the next 5 s, from wheel speed and gyro. This stands in for the model's lane lines, which the comma has live.
- **Answer key:** a camera track goes from clearly in the next lane (near side > 2.4 m away) to straddling our path, in 0.6–7 s, and stays there 1 s. Our own blinker must be off.
- **Partial intrusion:** a car pokes ≥ 0.3 m into our lane, then leaves. Reacting is fine, so these aren't counted as false.
- **False braking:** a reaction with no cut-in or intrusion, where the planner's follow-distance rule would actually brake.
