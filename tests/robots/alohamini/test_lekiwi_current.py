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

"""AlohaMini 电流保护与阶段一诊断的离线测试。

用假总线替换 Feetech 总线，不连接任何硬件。
"""

import json

import pytest

from lerobot.robots.alohamini import lekiwi as lekiwi_module
from lerobot.robots.alohamini.config_lekiwi import LeKiwiConfig
from lerobot.robots.alohamini.current_diagnostics import CurrentDiagnostics
from lerobot.robots.alohamini.lekiwi import LeKiwi

BASE_ACTION = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


class FakeBus:
    def __init__(self, port, motors, calibration=None):
        self.port = port
        self.motors = dict(motors)
        self.calibration = calibration or {}
        self.is_connected = True
        self.sync_read_handlers = {}
        self.read_handlers = {}
        self.sync_write_calls = []
        self.write_calls = []
        self.disconnect_count = 0

    def sync_read(self, data_name, motors=None, normalize=True):
        handler = self.sync_read_handlers.get(data_name)
        if handler is None:
            raise AssertionError(f"unexpected sync_read: {data_name}")
        return handler(list(motors) if motors is not None else list(self.motors))

    def sync_write(self, data_name, values, normalize=True, num_retry=0):
        self.sync_write_calls.append((data_name, dict(values)))
        return dict(values)

    def read(self, data_name, motor, normalize=True, num_retry=0):
        handler = self.read_handlers.get(data_name)
        if handler is None:
            raise AssertionError(f"unexpected read: {data_name}")
        return handler(motor)

    def write(self, data_name, motor, value, normalize=True, num_retry=0):
        self.write_calls.append((data_name, motor, value))
        return value

    def disconnect(self, disable_torque=True):
        self.is_connected = False
        self.disconnect_count += 1


def _install_handlers(robot) -> None:
    left = robot.left_bus
    right = robot.right_bus

    left.sync_read_handlers["Present_Position"] = (
        lambda motors: {name: robot.left_positions[name] for name in motors}
    )
    right.sync_read_handlers["Present_Position"] = (
        lambda motors: {name: robot.right_positions[name] for name in motors}
    )
    left.sync_read_handlers["Present_Velocity"] = lambda motors: dict.fromkeys(motors, 0)
    left.sync_read_handlers["Present_Current"] = lambda motors: dict.fromkeys(motors, 0)
    right.sync_read_handlers["Present_Current"] = lambda motors: dict.fromkeys(motors, 0)

    left.read_handlers["Present_Position"] = lambda motor: 0
    left.read_handlers["Present_Velocity"] = lambda motor: 0


def _make_robot(tmp_path, monkeypatch, diagnostics_path=None):
    monkeypatch.setattr(lekiwi_module, "FeetechMotorsBus", FakeBus)
    config = LeKiwiConfig(
        id="test",
        calibration_dir=tmp_path,
        robot_model="alohamini2",
        cameras={},
        current_diagnostics_path=diagnostics_path,
    )
    robot = LeKiwi(config)
    robot._overcurrent_trip_n = 3
    robot.left_positions = dict.fromkeys(robot.left_arm_motors, 0.0)
    robot.right_positions = dict.fromkeys(robot.right_arm_motors, 0.0)
    _install_handlers(robot)
    return robot


@pytest.fixture
def robot(tmp_path, monkeypatch):
    return _make_robot(tmp_path, monkeypatch)


@pytest.fixture
def diag_robot(tmp_path, monkeypatch):
    robot = _make_robot(tmp_path, monkeypatch, diagnostics_path=tmp_path / "diag.jsonl")
    robot._diagnostics._flush_every = 1
    return robot


def _set_currents(bus, overrides: dict[str, int]) -> None:
    bus.sync_read_handlers["Present_Current"] = (
        lambda motors: {name: overrides.get(name, 0) for name in motors}
    )


def _read_records(path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def test_positive_and_negative_currents_share_magnitude(robot):
    _set_currents(robot.left_bus, {"arm_left_elbow_flex": -400})
    robot.read_and_check_currents(limit_ma=2000, print_currents=False)
    negative_count = robot._overcurrent_count["arm_left_elbow_flex"]

    robot._overcurrent_count.clear()
    _set_currents(robot.left_bus, {"arm_left_elbow_flex": 400})
    robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    assert negative_count == 1
    assert robot._overcurrent_count["arm_left_elbow_flex"] == 1


def test_low_current_does_not_count(robot):
    _set_currents(robot.left_bus, {"arm_left_elbow_flex": -10})
    currents = robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    assert currents["arm_left_elbow_flex"] == 65.0
    assert robot._overcurrent_count["arm_left_elbow_flex"] == 0


def test_non_lift_overcurrent_stops_and_exits(robot):
    _set_currents(robot.left_bus, {"arm_left_elbow_flex": 400})

    for _ in range(2):
        robot.read_and_check_currents(limit_ma=2000, print_currents=False)
    assert robot._overcurrent_count["arm_left_elbow_flex"] == 2

    with pytest.raises(SystemExit):
        robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    assert robot.left_bus.disconnect_count == 1
    assert robot.right_bus.disconnect_count == 1
    stopped_velocities = [
        values
        for name, values in robot.left_bus.sync_write_calls
        if name == "Goal_Velocity"
    ]
    assert {"base_left_wheel": 0, "base_back_wheel": 0, "base_right_wheel": 0} in stopped_velocities


def test_lift_overcurrent_latches_without_exiting(robot):
    _set_currents(robot.left_bus, {"lift_axis": 400})

    for _ in range(3):
        robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    assert robot._lift_fault_latched is True
    assert robot.left_bus.disconnect_count == 0
    assert any(
        data_name == "Goal_Velocity" and motor == "lift_axis" and value == 0
        for data_name, motor, value in robot.left_bus.write_calls
    )

    robot._overcurrent_count.clear()
    _set_currents(robot.left_bus, {"lift_axis": 400})
    robot.read_and_check_currents(limit_ma=2000, print_currents=False)
    assert robot._overcurrent_count["lift_axis"] == 0


def test_latched_lift_ignores_new_height_commands(robot):
    robot._lift_fault_latched = True
    robot.left_bus.write_calls.clear()

    action = {**BASE_ACTION, "lift_axis.height_mm": 100.0}
    robot.send_action(action)

    lift_writes = [
        value
        for data_name, motor, value in robot.left_bus.write_calls
        if data_name == "Goal_Velocity" and motor == "lift_axis"
    ]
    assert lift_writes == [0]


def test_overcurrent_counter_resets_after_release(robot):
    _set_currents(robot.left_bus, {"arm_left_elbow_flex": 400})
    for _ in range(2):
        robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    _set_currents(robot.left_bus, {"arm_left_elbow_flex": 0})
    robot.read_and_check_currents(limit_ma=2000, print_currents=False)
    assert robot._overcurrent_count["arm_left_elbow_flex"] == 0

    _set_currents(robot.left_bus, {"arm_left_elbow_flex": 400})
    for _ in range(2):
        robot.read_and_check_currents(limit_ma=2000, print_currents=False)
    assert robot._overcurrent_count["arm_left_elbow_flex"] == 2


def test_duplicate_ids_are_reported_per_bus(diag_robot):
    _set_currents(diag_robot.left_bus, {"arm_left_shoulder_pan": -10})
    _set_currents(diag_robot.right_bus, {"arm_right_shoulder_pan": 10})

    diag_robot.read_and_check_currents(limit_ma=2000, print_currents=False)

    records = [
        record
        for record in _read_records(diag_robot.diagnostics.path)
        if record["kind"] == "current" and record["motor_id"] == 1
    ]
    assert {
        (record["bus"], record["motor_name"], record["counts"], record["ma"])
        for record in records
    } == {
        ("left", "arm_left_shoulder_pan", -10, 65.0),
        ("right", "arm_right_shoulder_pan", 10, 65.0),
    }


def test_current_read_failure_keeps_protection_state(robot):
    robot._overcurrent_count["arm_left_shoulder_pan"] = 2

    def _fail(_motors):
        raise ConnectionError("bad packet")

    robot.left_bus.sync_read_handlers["Present_Current"] = _fail
    robot.get_observation()

    assert robot._current_comm_fail_count == 1
    assert robot._overcurrent_count["arm_left_shoulder_pan"] == 2

    robot._current_comm_fail_limit = 1
    robot._last_current_poll_t = 0.0
    with pytest.raises(ConnectionError):
        robot.get_observation()

    assert any(
        values.get("base_left_wheel") == 0
        for name, values in robot.left_bus.sync_write_calls
        if name == "Goal_Velocity"
    )


def test_stale_position_cache_skips_side_and_marks_not_fresh(diag_robot):
    diag_robot.get_observation()

    def _fail(_motors):
        raise ConnectionError("bad position packet")

    diag_robot.left_bus.sync_read_handlers["Present_Position"] = _fail
    diag_robot._last_current_poll_t = 0.0
    observation = diag_robot.get_observation()

    assert observation["arm_left_shoulder_pan.pos"] == 0.0
    assert diag_robot._arm_bus_degraded["left"] is True

    diag_robot.left_bus.sync_write_calls.clear()
    diag_robot.send_action({**BASE_ACTION, "arm_left_shoulder_pan.pos": 5.0})
    assert not any(
        name == "Goal_Position" for name, _values in diag_robot.left_bus.sync_write_calls
    )

    records = [
        record
        for record in _read_records(diag_robot.diagnostics.path)
        if record["kind"] == "current" and record["motor_name"] == "arm_left_shoulder_pan"
    ]
    assert records[-1]["pos_fresh"] is False
    assert records[-1]["pos_age_ms"] is not None


def test_first_frame_after_recovery_resumes_writes(diag_robot):
    def _fail(_motors):
        raise ConnectionError("bad position packet")

    diag_robot.get_observation()
    diag_robot.left_bus.sync_read_handlers["Present_Position"] = _fail
    diag_robot.get_observation()
    diag_robot.get_observation()
    assert diag_robot._arm_bus_degraded["left"] is True

    diag_robot.left_bus.sync_read_handlers["Present_Position"] = (
        lambda motors: {name: diag_robot.left_positions[name] for name in motors}
    )
    diag_robot._last_current_poll_t = 0.0
    diag_robot.get_observation()

    assert diag_robot._arm_bus_degraded["left"] is False

    diag_robot.left_bus.sync_write_calls.clear()
    diag_robot.send_action({**BASE_ACTION, "arm_left_shoulder_pan.pos": 5.0})
    assert any(
        name == "Goal_Position" for name, _values in diag_robot.left_bus.sync_write_calls
    )

    records = [
        record
        for record in _read_records(diag_robot.diagnostics.path)
        if record["kind"] == "current" and record["motor_name"] == "arm_left_shoulder_pan"
    ]
    assert records[-1]["pos_fresh"] is True


def test_diagnostics_link_goal_and_position(diag_robot):
    diag_robot.send_action({**BASE_ACTION, "arm_left_shoulder_pan.pos": 10.0})
    diag_robot.left_positions["arm_left_shoulder_pan"] = 4.0
    diag_robot._last_current_poll_t = 0.0
    diag_robot.get_observation()

    records = [
        record
        for record in _read_records(diag_robot.diagnostics.path)
        if record["kind"] == "current" and record["motor_name"] == "arm_left_shoulder_pan"
    ]
    record = records[-1]

    assert record["goal"] == 10.0
    assert record["goal_unit"] == "normalized"
    assert record["goal_age_ms"] is not None
    assert record["pos"] == 4.0
    assert record["goal_error"] == 6.0
    assert record["over_limit"] is False
    assert record["current_read_ms"] is not None
    assert record["poll_interval_ms"] is not None


def test_diagnostics_disabled_by_default(robot):
    assert robot.diagnostics is None
    robot.get_observation()
    assert not (robot.calibration_dir / "diag.jsonl").exists()


def test_diagnostics_records_loop_timing(diag_robot):
    diag_robot.get_observation()

    loop_records = [
        record
        for record in _read_records(diag_robot.diagnostics.path)
        if record["kind"] == "loop"
    ]
    assert loop_records
    assert loop_records[-1]["loop_kind"] == "robot"
    for field in (
        "loop_ms",
        "arm_left_ms",
        "base_ms",
        "arm_right_ms",
        "lift_ms",
        "cameras_total_ms",
    ):
        assert loop_records[-1][field] is not None


def test_current_diagnostics_sink_writes_jsonl(tmp_path):
    sink = CurrentDiagnostics(tmp_path / "nested" / "diag.jsonl", flush_every=1)
    sink.record_current(
        bus="left",
        motor_id=2,
        motor_name="arm_left_shoulder_lift",
        model="sts3215",
        counts=-10,
        ma=65.0,
        limit_ma=2000.0,
        consecutive=0,
        over_limit=False,
        current_read_ms=3.5,
        poll_interval_ms=200.0,
        pos=1.0,
        pos_unit="normalized",
        pos_age_ms=12.0,
        pos_fresh=True,
        goal=2.0,
        goal_unit="normalized",
        goal_age_ms=5.0,
        goal_error=1.0,
        speed=0.5,
        speed_unit="normalized_s",
    )
    sink.record_loop(loop_kind="robot", loop_ms=66.0, cameras_ms={"forward": 12.0})
    sink.record_event("overcurrent_trip", motor_name="arm_left_elbow_flex")
    sink.close()

    records = _read_records(sink.path)
    assert [record["kind"] for record in records] == ["current", "loop", "event"]
    assert records[0]["counts"] == -10
    assert records[1]["cameras_ms"] == {"forward": 12.0}
    assert records[2]["event"] == "overcurrent_trip"
    assert all(record["t_mono"] > 0 for record in records)


def test_current_diagnostics_sanitizes_non_finite_values(tmp_path):
    sink = CurrentDiagnostics(tmp_path / "diag.jsonl", flush_every=1)
    sink.record_event("probe", value=float("nan"))
    sink.close()

    records = _read_records(sink.path)
    assert records[0]["value"] is None


def test_current_diagnostics_write_failure_is_contained(tmp_path, capsys):
    sink = CurrentDiagnostics(tmp_path / "diag.jsonl", flush_every=1)
    sink._file.close()

    sink.record_event("after_failure")
    sink.record_event("after_failure_again")

    captured = capsys.readouterr()
    assert "诊断输出已停用" in captured.out


def test_lift_disabled_reports_zero_height_and_ignores_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(lekiwi_module, "FeetechMotorsBus", FakeBus)
    config = LeKiwiConfig(
        id="test",
        calibration_dir=tmp_path,
        robot_model="alohamini2",
        cameras={},
        lift_enabled=False,
    )
    robot = LeKiwi(config)

    assert robot.lift.enabled is False

    obs = {}
    robot.lift.contribute_observation(obs)
    assert obs["lift_axis.height_mm"] == 0.0
    assert obs["lift_axis.vel"] == 0

    robot.lift.apply_action({"lift_axis.height_mm": 100.0, "lift_axis.vel": 50})
    assert robot.left_bus.write_calls == []


# ---------------------------------------------------------------------------
# 相机掉帧/重枚举容错
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402

from lerobot.robots.alohamini.lekiwi import CameraUnavailableError  # noqa: E402


class FakeCamera:
    """最小相机替身：可注入若干次读超时，记录重连调用。"""

    def __init__(self, frame):
        self.frame = frame
        self.fail_reads = 0
        self.is_connected = True
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.async_read_calls = 0
        self.read_latest_calls = 0

    def async_read(self, timeout_ms=200):
        self.async_read_calls += 1
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise TimeoutError("fake camera timeout")
        return self.frame

    def read_latest(self, max_age_ms=500):
        self.read_latest_calls += 1
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise TimeoutError("fake camera timeout")
        return self.frame

    def connect(self, warmup=True):
        self.connect_calls += 1
        self.is_connected = True

    def disconnect(self):
        self.disconnect_calls += 1
        self.is_connected = False


def test_camera_transient_timeout_reuses_last_frame_and_reconnects(robot):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam = FakeCamera(frame)
    robot.cameras = {"wrist_right": cam}

    first = robot.get_observation()
    assert first["wrist_right"] is frame

    cam.fail_reads = 1
    second = robot.get_observation()
    assert second["wrist_right"] is frame
    assert cam.disconnect_calls == 1
    assert cam.connect_calls == 1

    third = robot.get_observation()
    assert third["wrist_right"] is frame


def test_camera_failure_before_first_frame_still_raises(robot):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam = FakeCamera(frame)
    cam.fail_reads = 1
    robot.cameras = {"wrist_right": cam}

    with pytest.raises(TimeoutError):
        robot.get_observation()


def test_camera_sustained_timeout_stops_and_raises(robot, monkeypatch):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam = FakeCamera(frame)
    robot.cameras = {"wrist_right": cam}
    robot.get_observation()

    robot._camera_max_stale_s = 0.0
    cam.fail_reads = 1
    stopped: list[str] = []
    monkeypatch.setattr(robot, "stop_base", lambda: stopped.append("base"))

    with pytest.raises(CameraUnavailableError):
        robot.get_observation()
    assert stopped == ["base"]


def test_disconnect_continues_after_one_bus_fails(robot, monkeypatch):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam = FakeCamera(frame)
    robot.cameras = {"wrist_right": cam}

    def broken_disconnect(*args, **kwargs):
        raise ConnectionError("left bus lost")

    monkeypatch.setattr(robot.left_bus, "disconnect", broken_disconnect)
    robot.disconnect()

    assert robot.right_bus.disconnect_count == 1
    assert cam.disconnect_calls == 1


def test_camera_latest_mode_avoids_waiting_for_next_frame(robot):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam = FakeCamera(frame)
    robot.cameras = {"wrist_right": cam}
    robot.config.camera_read_mode = "latest"

    observation = robot.get_observation()

    assert observation["wrist_right"] is frame
    assert cam.read_latest_calls == 1
    assert cam.async_read_calls == 0
