import sys
import types

from openpilot.sunnypilot.selfdrive.vehicle_watch import vehicle_watchd


def test_loads_without_the_onnx_package(monkeypatch):
  # The comma 4 has no `onnx` package. openpilot 1.0's tinygrad reads the file itself. Fork 1.0's drive found nothing
  # because the loader imported `onnx` first.
  made = []

  class FakeRunner:
    def __init__(self, path):
      made.append(path)

  fake = types.ModuleType("tinygrad.nn.onnx")
  fake.OnnxRunner = FakeRunner
  monkeypatch.setitem(sys.modules, "tinygrad.nn.onnx", fake)
  monkeypatch.setitem(sys.modules, "onnx", None)   # importing it raises ImportError
  runner = vehicle_watchd._onnx_runner("/data/media/0/vehicle_watch/yolox_nano.onnx")
  assert isinstance(runner, FakeRunner) and made == ["/data/media/0/vehicle_watch/yolox_nano.onnx"]
