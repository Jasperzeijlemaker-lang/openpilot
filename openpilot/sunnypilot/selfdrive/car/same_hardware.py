"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Newer model years that carry over the hardware of a supported car, but whose firmware is too new for the fingerprint
list. openpilot would put them in dashcam mode. When nothing else matched and the firmware clearly comes from one of
these cars, card.py uses the supported platform instead, as if it had been picked in sunnylink.
"""
from opendbc.car.structs import CarParams

Ecu = CarParams.Ecu

# platform -> (ECU, firmware prefix, part-number prefix, newest firmware date allowed as YYMMDD)
SAME_HARDWARE = {
  # 2025 Hyundai Ioniq 6 (US 2023-2025 is one generation): same front camera (99211-KL...), radar and harness as the
  # 2023-24. opendbc only accepts Ioniq 6 front cameras with firmware dated 2022-10 to 2023-09. Dates up to the end of 2025
  # are let through; the facelift (2026 model year) is not, since it has not been checked.
  "HYUNDAI_IONIQ_6": (Ecu.fwdCamera, b'\xf1\x00CE  MFC  AT ', b'99211-KL', b'251231'),
}


def same_hardware_platform(car_fw) -> str | None:
  for platform, (ecu, prefix, part, newest) in SAME_HARDWARE.items():
    for fw in car_fw:
      version = bytes(fw.fwVersion)
      if fw.ecu != ecu or not version.startswith(prefix):
        continue
      fields = version.split()
      if len(fields) < 2 or not fields[-2].startswith(part):
        continue
      date = fields[-1]
      if len(date) == 6 and date.isdigit() and date <= newest:
        return platform
  return None
