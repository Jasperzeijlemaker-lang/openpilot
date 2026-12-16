from opendbc.car.structs import CarParams
from openpilot.sunnypilot.selfdrive.car.same_hardware import same_hardware_platform

Ecu = CarParams.Ecu


def fw(ecu, version):
  f = CarParams.CarFw()
  f.ecu = ecu
  f.fwVersion = version
  return f


CAMERA_2025 = b'\xf1\x00CE  MFC  AT USA LHD 1.00 1.07 99211-KL000 240620'
RADAR = b'\xf1\x00CE__ RDR -----      1.00 1.02 99110-KL000         '


def test_2025_ioniq_6_is_recognized():
  assert same_hardware_platform([fw(Ecu.fwdRadar, RADAR), fw(Ecu.fwdCamera, CAMERA_2025)]) == "HYUNDAI_IONIQ_6"


def test_canada_and_europe_cameras_too():
  for region in (b'CAN', b'EUR'):
    v = CAMERA_2025.replace(b'USA', region)
    assert same_hardware_platform([fw(Ecu.fwdCamera, v)]) == "HYUNDAI_IONIQ_6"


def test_a_camera_newer_than_2025_is_not():
  assert same_hardware_platform([fw(Ecu.fwdCamera, CAMERA_2025.replace(b'240620', b'260115'))]) is None


def test_other_cars_are_not():
  ioniq_5 = b'\xf1\x00NE1 MFC  AT USA LHD 1.00 1.06 99211-GI010 230110'
  tucson = b'\xf1\x00NX4 FR_CMR AT USA LHD 1.00 1.00 99211-N9220 14K'
  assert same_hardware_platform([fw(Ecu.fwdCamera, ioniq_5), fw(Ecu.fwdCamera, tucson)]) is None


def test_a_different_camera_part_is_not():
  assert same_hardware_platform([fw(Ecu.fwdCamera, CAMERA_2025.replace(b'99211-KL000', b'99211-AB000'))]) is None


def test_the_prefix_must_be_on_the_camera():
  assert same_hardware_platform([fw(Ecu.fwdRadar, CAMERA_2025)]) is None


def test_nothing_read():
  assert same_hardware_platform([]) is None
