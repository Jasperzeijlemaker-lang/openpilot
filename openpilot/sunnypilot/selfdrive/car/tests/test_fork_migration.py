from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.interfaces import FORK_SETTINGS_MIGRATION, _migrate_fork_settings


class TestForkMigration:
  def setup_method(self):
    self.params = Params()

  def test_turns_merge_assist_test_only_off_once(self):
    self.params.put("ForkSettingsMigration", 0)
    self.params.put_bool("SmartCruiseControlMergeTestOnly", True)   # stored from the old default
    _migrate_fork_settings(self.params)
    assert not self.params.get_bool("SmartCruiseControlMergeTestOnly")
    assert int(self.params.get("ForkSettingsMigration")) == FORK_SETTINGS_MIGRATION

  def test_drivers_later_choice_is_kept(self):
    self.params.put("ForkSettingsMigration", FORK_SETTINGS_MIGRATION)
    self.params.put_bool("SmartCruiseControlMergeTestOnly", True)   # driver turned it back on after the migration
    _migrate_fork_settings(self.params)
    assert self.params.get_bool("SmartCruiseControlMergeTestOnly")
