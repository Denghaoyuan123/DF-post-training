"""Robotiq socket gripper client (raw 0-255 position, capped speed/force).

Faithfully extracted from ``deploy_pi05_haoyuan.py`` ``RobotiqSocketGripperClient``
(lines 1330-1372) with the contract-mandated changes:

* Takes a :class:`openpi_rollout.config.RobotConfig` instead of loose args; the speed
  and force caps come from ``gripper_speed_percent`` / ``gripper_force_percent``
  (percent of the 0-255 command range) rather than module globals.
* Imports the bundled driver ``openpi_rollout.vendor.robotiq_gripper`` instead of a
  ``sys.path``-injected external module directory.

The a1_0708 checkpoint uses ``high == closed`` (raw 0 = open, raw 255 = closed).
Force is capped near-zero by default (tuned for delicate PC parts).
"""

from __future__ import annotations

import numpy as np

from openpi_rollout.config import RobotConfig
from openpi_rollout.vendor import robotiq_gripper

# from deploy_pi05_haoyuan.py:70
ROBOTIQ_MAX_CMD_VALUE = 255


class RobotiqGripperClient:
    """Thin wrapper over the vendored ``RobotiqGripper`` driver with capped speed/force."""

    def __init__(self, config: RobotConfig):
        self._config = config
        self._gripper = robotiq_gripper.RobotiqGripper()
        self._gripper.connect(hostname=config.ip, port=int(config.gripper_port))
        self._min_pos = int(self._gripper.get_min_position())
        self._max_pos = int(self._gripper.get_max_position())

        # Percent-of-range caps -> raw 0..255 command caps (from deploy_pi05_haoyuan.py:71-74).
        speed_cap = max(0, int(round(ROBOTIQ_MAX_CMD_VALUE * float(config.gripper_speed_percent) / 100.0)))
        force_cap = max(0, int(round(ROBOTIQ_MAX_CMD_VALUE * float(config.gripper_force_percent) / 100.0)))
        self._speed = max(0, min(speed_cap, ROBOTIQ_MAX_CMD_VALUE))
        self._force = max(0, min(force_cap, ROBOTIQ_MAX_CMD_VALUE))
        self._last_command_position: int | None = None

    # -- range -------------------------------------------------------------- #
    @property
    def max_position(self) -> int:
        return self._max_pos

    @property
    def min_position(self) -> int:
        return self._min_pos

    # -- normalized <-> raw ------------------------------------------------- #
    def normalized_to_raw(self, gripper_norm: float) -> int:
        """[0,1] normalized aperture -> clamped raw 0..255 position."""
        norm = float(np.clip(gripper_norm, 0.0, 1.0))
        return int(np.clip(int(round(norm * self._max_pos)), self._min_pos, self._max_pos))

    def raw_to_normalized(self, raw_position: float) -> float:
        """Raw 0..255 position -> [0,1] normalized aperture."""
        denom = float(max(self._max_pos, 1))
        return float(np.clip(float(raw_position) / denom, 0.0, 1.0))

    # -- read --------------------------------------------------------------- #
    def get_current_position(self) -> float:
        # from deploy_pi05_haoyuan.py:1357-1358
        return float(self._gripper.get_current_position())

    def get_current_position_norm(self) -> float:
        return self.raw_to_normalized(self.get_current_position())

    # -- command ------------------------------------------------------------ #
    def command_position(self, raw_position: int) -> int:
        """Command a raw 0..255 position (deduped); returns the clipped raw value.

        from deploy_pi05_haoyuan.py:1360-1365
        """
        clipped = int(np.clip(int(raw_position), self._min_pos, self._max_pos))
        if clipped != self._last_command_position:
            self._gripper.move(clipped, self._speed, self._force)
            self._last_command_position = clipped
        return clipped

    def command_norm(self, gripper_norm: float) -> int:
        """Command a normalized [0,1] aperture; returns the clipped raw value."""
        return self.command_position(self.normalized_to_raw(gripper_norm))

    def disconnect(self) -> None:
        # from deploy_pi05_haoyuan.py:1367-1371
        try:
            self._gripper.disconnect()
        except Exception:
            pass
