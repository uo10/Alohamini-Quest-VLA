# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiftAxis.home() 离线测试（假总线 + 虚拟时钟，不需要硬件）。"""

import pytest

import lerobot.robots.alohamini.lift_axis as lift_module
from lerobot.robots.alohamini.lift_axis import LiftAxis, LiftAxisConfig

T0 = 100.0
TICKS_PER_REV = 4096.0


class FakeClock:
    def __init__(self, start: float = T0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeBus:
    def __init__(self, position_fn, current_fn=None, torque_read=1):
        self.position_fn = position_fn
        self.current_fn = current_fn
        self.torque_read = torque_read
        self.writes = []
        self.reads = []

    def read(self, data_name, name, normalize=False, num_retry=0):
        self.reads.append((data_name, name))
        if data_name == "Present_Position":
            return self.position_fn()
        if data_name == "Present_Current":
            if self.current_fn is None:
                raise RuntimeError("current unavailable")
            return self.current_fn()
        if data_name == "Torque_Enable":
            return self.torque_read
        raise AssertionError(f"unexpected read: {data_name}")

    def write(self, data_name, name, value, normalize=True, num_retry=0):
        self.writes.append((data_name, name, value))

    def goal_velocity_writes(self):
        return [value for item, _, value in self.writes if item == "Goal_Velocity"]


def _make_axis(monkeypatch, bus, **cfg_overrides):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    cfg = LiftAxisConfig(**cfg_overrides)
    return LiftAxis(cfg, bus_left=bus, bus_right=None), clock


def _ramp_then_stop(clock, ramp_s: float, cruise_ticks_s: float, stop_s: float, start_tick: int = 1000):
    """Ramp 0 -> cruise speed, cruise until stop_s, then hold position."""

    def position():
        t = max(0.0, clock.now - T0)
        if t <= ramp_s:
            displacement = 0.5 * (cruise_ticks_s / ramp_s) * t * t
        else:
            displacement = (
                0.5 * cruise_ticks_s * ramp_s
                + cruise_ticks_s * (min(t, stop_s) - ramp_s)
            )
        return (start_tick + displacement) % TICKS_PER_REV

    return position


def test_acceleration_ramp_with_high_current_does_not_exit_early(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(
        _ramp_then_stop(clock, ramp_s=0.25, cruise_ticks_s=100.0, stop_s=1.5),
        current_fn=lambda: 40,  # 260 mA the whole time, including acceleration
    )
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)

    axis._z0_deg = 0.0
    axis.home()

    assert axis._z0_deg != 0.0
    assert bus.goal_velocity_writes()[-1] == 0
    # The stop is confirmed only after the cruise phase ends.
    assert clock.now > T0 + 1.5


def test_current_and_zero_speed_confirm_and_zero(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(
        lambda: 1000 + 200 * min(max(0.0, clock.now - T0), 0.5),
        current_fn=lambda: 20 if clock.now < T0 + 0.5 else 300,
    )
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)

    axis.home()

    assert axis._z0_deg < 0  # dir_sign=-1 and the axis moved down
    assert bus.goal_velocity_writes()[-1] == 0
    assert clock.now == pytest.approx(T0 + 0.5 + 0.3 + 0.2, abs=0.15)


def test_no_motion_with_low_current_times_out_without_zeroing(monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(lambda: 1000, current_fn=lambda: 13)
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)
    axis._z0_deg = 12.3

    with pytest.raises(RuntimeError, match="未能确认到达机械下限"):
        axis.home()

    assert axis._z0_deg == pytest.approx(12.3)
    assert bus.goal_velocity_writes()[-1] == 0


def test_continuous_motion_times_out_and_preserves_zero(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(
        lambda: (1000 + 200 * (clock.now - T0)) % TICKS_PER_REV,
        current_fn=lambda: 300,
    )
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)
    axis._z0_deg = 4.5

    with pytest.raises(RuntimeError, match="未能确认到达机械下限"):
        axis.home()

    assert axis._z0_deg == pytest.approx(4.5)
    assert bus.goal_velocity_writes()[-1] == 0


def test_current_read_failure_never_confirms_stop(monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(lambda: 1000, current_fn=None)  # every read raises
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)
    axis._z0_deg = 7.1

    with pytest.raises(RuntimeError, match="未能确认到达机械下限"):
        axis.home()

    assert axis._z0_deg == pytest.approx(7.1)
    assert "Present_Current unavailable" in capsys.readouterr().out


def test_use_current_false_uses_longer_zero_speed_window(monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(lambda: 1000, current_fn=None)
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)

    axis.home(use_current=False)

    assert "current feedback disabled" in capsys.readouterr().out
    assert bus.goal_velocity_writes()[-1] == 0
    # grace 0.3 s + speed-only hold 1.0 s + settle 0.2 s
    assert clock.now == pytest.approx(T0 + 1.5, abs=0.2)


def test_extended_tick_wrap_during_homing(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    # Start at 4080 and move +60 ticks: the raw position wraps to 44.
    bus = FakeBus(
        lambda: (4080 + 200 * min(max(0.0, clock.now - T0), 0.3)) % TICKS_PER_REV,
        current_fn=lambda: 20 if clock.now < T0 + 0.3 else 300,
    )
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)

    axis.home()

    assert axis._extended_ticks == pytest.approx(60.0, abs=1.0)
    assert axis._z0_deg == pytest.approx(-60.0 * 360.0 / TICKS_PER_REV, abs=0.2)


def test_torque_enabled_before_positive_drive(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(lambda: 1000, current_fn=lambda: 300)
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)

    axis.home()

    torque_index = next(i for i, w in enumerate(bus.writes) if w[0] == "Torque_Enable")
    drive_index = next(
        i
        for i, w in enumerate(bus.writes)
        if w[0] == "Goal_Velocity" and w[2] == LiftAxisConfig().home_down_speed
    )

    assert torque_index < drive_index
    assert all(
        w[2] == 0 for i, w in enumerate(bus.writes) if i < torque_index and w[0] == "Goal_Velocity"
    )


def test_torque_enable_failure_aborts_before_drive(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(lift_module, "time", clock)
    bus = FakeBus(lambda: 1000, current_fn=lambda: 300, torque_read=0)
    axis = LiftAxis(LiftAxisConfig(), bus_left=bus, bus_right=None)
    axis._z0_deg = 9.9

    with pytest.raises(RuntimeError, match="扭矩使能确认失败"):
        axis.home()

    assert axis._z0_deg == pytest.approx(9.9)
    assert LiftAxisConfig().home_down_speed not in bus.goal_velocity_writes()
