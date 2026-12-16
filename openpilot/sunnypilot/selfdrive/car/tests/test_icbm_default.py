from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.interfaces import _initialize_intelligent_cruise_button_management as init_icbm

KEY = "IntelligentCruiseButtonManagement"


def _run(params):
  CP = structs.CarParams(openpilotLongitudinalControl=False)
  CP_SP = structs.CarParamsSP(intelligentCruiseButtonManagementAvailable=True, pcmCruiseSpeed=True)
  init_icbm(CP, CP_SP, params)
  return CP_SP.pcmCruiseSpeed


class TestIcbmDefault:
  def setup_method(self):
    self.params = Params()

  def test_missing_key_uses_default_on(self):
    # The UI clears the key before it has car params. That must not switch ICBM off.
    self.params.remove(KEY)
    assert _run(self.params) is False

  def test_driver_turned_off_stays_off(self):
    self.params.put_bool(KEY, False)
    assert _run(self.params) is True

  def test_on(self):
    self.params.put_bool(KEY, True)
    assert _run(self.params) is False
