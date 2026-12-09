#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import contextlib
import inspect
import logging
import os
import time
from functools import cached_property
from itertools import chain
from typing import Any
import sys

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.processor import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import (
    FeetechMotorsBus,
    OperatingMode,
)
from lerobot.motors.feetech.tables import STS_CURRENT_MA_PER_COUNT

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_lekiwi import LeKiwiConfig
from .current_diagnostics import CurrentDiagnostics

logger = logging.getLogger(__name__)


class CameraUnavailableError(RuntimeError):
    """Raised when a camera has no valid frame for longer than the recovery window."""


from .lift_axis import LiftAxis, LiftAxisConfig


# Per-model hardware specifications.
# standard_motor : motor model used for all arm joints except heavy-load joints in 6dof,
#                  and for all three base wheels.
# heavy_motor    : motor model used for shoulder_lift and elbow_flex in am-arm-6dof.
# lift_motor     : motor model used for the lift axis.
_ROBOT_SPECS: dict[str, dict] = {
    "alohamini1": {
        "arm_dof": "so-arm-5dof",
        "standard_motor": "sts3215",
        "heavy_motor": "sts3215",   # 5dof has no heavy-joint distinction
        "lift_motor": "sts3215",
        "lead_mm_per_rev": 84.0,
    },
    "alohamini2": {
        "arm_dof": "am-arm-6dof",
        "standard_motor": "sts3215",
        "heavy_motor": "sts3215",
        "lift_motor": "sts3215",
        "lead_mm_per_rev": 131.0,
    },
    "alohamini2pro": {
        "arm_dof": "am-arm-6dof",
        "standard_motor": "sts3250",
        "heavy_motor": "sts3095",   # heavy joints stay sts3095
        "lift_motor": "sts3095",
        "lead_mm_per_rev": 131.0,
    },
}


class LeKiwi(Robot):
    """
    The robot includes a three omniwheel mobile base and a remote follower arm.
    The leader arm is connected locally (on the laptop) and its joint positions are recorded and then
    forwarded to the remote follower arm (after applying a safety clamp).
    In parallel, keyboard teleoperation is used to generate raw velocity commands for the wheels.
    """

    config_class = LeKiwiConfig
    name = "lekiwi"

    def __init__(self, config: LeKiwiConfig):
        super().__init__(config)
        self.config = config
        norm_mode_body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100

        if config.robot_model not in _ROBOT_SPECS:
            raise ValueError(
                f"Unknown robot_model '{config.robot_model}'. "
                f"Expected one of: {list(_ROBOT_SPECS.keys())}."
            )
        specs = _ROBOT_SPECS[config.robot_model]
        sm = specs["standard_motor"]   # e.g. sts3215 or sts3250
        hm = specs["heavy_motor"]      # e.g. sts3095 (shoulder_lift, elbow_flex in 6dof)
        lm = specs["lift_motor"]       # e.g. sts3095 or sts3215

        if specs["arm_dof"] == "am-arm-6dof":
            left_arm_motors_cfg = {
                "arm_left_shoulder_pan": Motor(1, sm, norm_mode_body),
                "arm_left_shoulder_lift": Motor(2, hm, norm_mode_body),
                "arm_left_elbow_flex": Motor(3, hm, norm_mode_body),
                "arm_left_wrist_flex": Motor(4, sm, norm_mode_body),
                "arm_left_wrist_yaw": Motor(5, sm, norm_mode_body),
                "arm_left_wrist_roll": Motor(6, sm, norm_mode_body),
                "arm_left_gripper": Motor(7, sm, MotorNormMode.RANGE_0_100),
            }
            right_arm_motors_cfg = {
                "arm_right_shoulder_pan": Motor(1, sm, norm_mode_body),
                "arm_right_shoulder_lift": Motor(2, hm, norm_mode_body),
                "arm_right_elbow_flex": Motor(3, hm, norm_mode_body),
                "arm_right_wrist_flex": Motor(4, sm, norm_mode_body),
                "arm_right_wrist_yaw": Motor(5, sm, norm_mode_body),
                "arm_right_wrist_roll": Motor(6, sm, norm_mode_body),
                "arm_right_gripper": Motor(7, sm, MotorNormMode.RANGE_0_100),
            }
            self._left_arm_state_keys = (
                "arm_left_shoulder_pan.pos",
                "arm_left_shoulder_lift.pos",
                "arm_left_elbow_flex.pos",
                "arm_left_wrist_flex.pos",
                "arm_left_wrist_yaw.pos",
                "arm_left_wrist_roll.pos",
                "arm_left_gripper.pos",
            )
            self._right_arm_state_keys = (
                "arm_right_shoulder_pan.pos",
                "arm_right_shoulder_lift.pos",
                "arm_right_elbow_flex.pos",
                "arm_right_wrist_flex.pos",
                "arm_right_wrist_yaw.pos",
                "arm_right_wrist_roll.pos",
                "arm_right_gripper.pos",
            )
        else:  # so-arm-5dof
            left_arm_motors_cfg = {
                "arm_left_shoulder_pan": Motor(1, sm, norm_mode_body),
                "arm_left_shoulder_lift": Motor(2, sm, norm_mode_body),
                "arm_left_elbow_flex": Motor(3, sm, norm_mode_body),
                "arm_left_wrist_flex": Motor(4, sm, norm_mode_body),
                "arm_left_wrist_roll": Motor(5, sm, norm_mode_body),
                "arm_left_gripper": Motor(6, sm, MotorNormMode.RANGE_0_100),
            }
            right_arm_motors_cfg = {
                "arm_right_shoulder_pan": Motor(1, sm, norm_mode_body),
                "arm_right_shoulder_lift": Motor(2, sm, norm_mode_body),
                "arm_right_elbow_flex": Motor(3, sm, norm_mode_body),
                "arm_right_wrist_flex": Motor(4, sm, norm_mode_body),
                "arm_right_wrist_roll": Motor(5, sm, norm_mode_body),
                "arm_right_gripper": Motor(6, sm, MotorNormMode.RANGE_0_100),
            }
            self._left_arm_state_keys = (
                "arm_left_shoulder_pan.pos",
                "arm_left_shoulder_lift.pos",
                "arm_left_elbow_flex.pos",
                "arm_left_wrist_flex.pos",
                "arm_left_wrist_roll.pos",
                "arm_left_gripper.pos",
            )
            self._right_arm_state_keys = (
                "arm_right_shoulder_pan.pos",
                "arm_right_shoulder_lift.pos",
                "arm_right_elbow_flex.pos",
                "arm_right_wrist_flex.pos",
                "arm_right_wrist_roll.pos",
                "arm_right_gripper.pos",
            )

        self.left_bus = FeetechMotorsBus(
            port=self.config.left_port,
            motors={
                **(left_arm_motors_cfg if not config.no_follower else {}),
                # base
                "base_left_wheel": Motor(8, sm, MotorNormMode.RANGE_M100_100),
                "base_back_wheel": Motor(9, sm, MotorNormMode.RANGE_M100_100),
                "base_right_wheel": Motor(10, sm, MotorNormMode.RANGE_M100_100),
                "lift_axis": Motor(11, lm, MotorNormMode.DEGREES),
            },
            calibration=self.calibration,
        )

        if not config.no_follower:
            self.right_bus = FeetechMotorsBus(
                port=self.config.right_port,
                motors={
                    **right_arm_motors_cfg,
                    #"lift_axis": Motor(12, "sts3215", MotorNormMode.DEGREES),
                },
                calibration=self.calibration,
            )
        else:
            self.right_bus = None

        if config.no_follower:
            self.left_arm_motors = []
            self.right_arm_motors = []
            self._left_arm_state_keys = ()
            self._right_arm_state_keys = ()
        else:
            self.left_arm_motors  = [m for m in self.left_bus.motors        if m.startswith("arm_left_")]
            self.right_arm_motors = [m for m in self.right_bus.motors if m.startswith("arm_right_")]

        self.base_motors = [m for m in self.left_bus.motors if m.startswith("base_")]

        # self.arm_motors = [motor for motor in self.left_bus.motors if motor.startswith("arm")]
        # self.base_motors = [motor for motor in self.left_bus.motors if motor.startswith("base")]

        self.cameras = make_cameras_from_configs(config.cameras)

        # 相机短暂掉帧/USB 重枚举时沿用最后一帧并尝试重连；
        # 超过这个时间仍无画面则停机并抛出 CameraUnavailableError。
        self._camera_max_stale_s = 3.0
        self._camera_reconnect_interval_s = 0.5
        # read_latest 模式下允许的最新帧年龄；超过则按超时处理。
        self._camera_latest_max_age_ms = 500
        self._camera_last_frame: dict[str, Any] = {}
        self._camera_outage_since: dict[str, float] = {}
        self._camera_last_reconnect_t: dict[str, float] = {}
        self._camera_last_warn_t: dict[str, float] = {}


        self.lift = LiftAxis(
            LiftAxisConfig(
                lead_mm_per_rev=specs["lead_mm_per_rev"],
                motor_model=lm,
                enabled=config.lift_enabled,
            ),
            bus_left=self.left_bus,
            bus_right=self.right_bus,
        )
        # Overcurrent debounce: require N consecutive over-limit reads
        # 电流保护状态。
        self._overcurrent_count: dict[str, int] = {}

        # 电流每 0.2 秒读取一次，即约 5 Hz。
        # 不再随着 Host 的每个 observation 周期读取。
        self._current_poll_interval_s = 0.2
        self._last_current_poll_t = 0.0

        # 5 Hz 下连续 3 次过流约为 0.6 秒。
        self._overcurrent_trip_n = 3

        # 允许偶发的损坏状态包，不因为单次通信抖动立刻退出。
        self._current_comm_fail_count = 0
        self._current_comm_fail_limit = 3

        self._last_currents_log_t = 0.0

        # 阶段一诊断：默认关闭，只记录读数与时序，不改变保护判定。
        self._diagnostics: CurrentDiagnostics | None = None
        diagnostics_path = getattr(config, "current_diagnostics_path", None)
        if diagnostics_path:
            try:
                self._diagnostics = CurrentDiagnostics(diagnostics_path)
            except OSError as exc:
                print(
                    "[CurrentDiagnostics] "
                    f"无法创建诊断文件，已停用：{exc}"
                )
            else:
                self._diagnostics.record_event(
                    "session_start",
                    robot_model=config.robot_model,
                    current_poll_interval_ms=self._current_poll_interval_s * 1e3,
                    overcurrent_trip_n=self._overcurrent_trip_n,
                    current_ma_per_count=STS_CURRENT_MA_PER_COUNT,
                )

        # 诊断关联状态：最近实际下发目标、位置采样与派生速度。
        self._diag_goal: dict[str, float] = {}
        self._diag_goal_t: dict[str, float] = {}
        self._diag_goal_unit: dict[str, str] = {}
        self._diag_pos: dict[str, float] = {}
        self._diag_pos_t: dict[str, float] = {}
        self._diag_speed: dict[str, float] = {}
        self._diag_base_vel_raw: dict[str, float] = {}
        self._diag_lift_height_mm: float | None = None
        self._diag_lift_height_t: float | None = None
        self._diag_lift_speed_mm_s: float | None = None
        self._diag_lift_vel_raw: float | None = None
        self._diag_send_action_ms: float | None = None
        self._diag_current_read_ms: float | None = None

        # 左右机械臂位置读取缓存。
        #
        # 完整摄像头和数据记录模式会增加系统调度负载，
        # USB 串口偶尔可能出现单次无状态包。单次抖动不应直接
        # 终止 Host，但通信异常期间也不能继续发送新的动作目标。
        self._arm_pos_cache: dict[str, dict[str, float]] = {
            "left": {},
            "right": {},
        }
        self._arm_pos_comm_fail_count: dict[str, int] = {
            "left": 0,
            "right": 0,
        }
        self._arm_pos_comm_fail_limit = 10
        self._arm_bus_degraded: dict[str, bool] = {
            "left": False,
            "right": False,
        }
        self._last_arm_pos_warning_t: dict[str, float] = {
            "left": 0.0,
            "right": 0.0,
        }


    @property
    def _state_ft(self) -> dict[str, type]:
        return dict.fromkeys(
            (
                *self._left_arm_state_keys,
                *self._right_arm_state_keys,
                "x.vel",
                "y.vel",
                "theta.vel",
                "lift_axis.height_mm",   # new
                #"lift_axis.vel",         # new (optional, for debugging)
            ),
            float,
        )

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._state_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._state_ft

    # @property
    # def is_connected(self) -> bool:
    #     return self.left_bus.is_connected and all(cam.is_connected for cam in self.cameras.values())
    
    @property
    def diagnostics(self) -> CurrentDiagnostics | None:
        return self._diagnostics

    @property
    def is_connected(self) -> bool:
        # 相机短暂掉线期间由 get_observation 内部重连，不能因此让整个
        # 机器人被判为未连接（否则 @check_if_not_connected 会先于重连逻辑
        # 抛出 DeviceNotConnectedError）。
        cams_ok = all(
            cam.is_connected or cam_key in self._camera_outage_since
            for cam_key, cam in self.cameras.items()
        )
        return self.left_bus.is_connected and (self.right_bus.is_connected if self.right_bus else True) and cams_ok


    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.left_bus.connect()
        if self.right_bus:
            self.right_bus.connect()
        if not self.is_calibrated and calibrate:
            logger.info(
                "Mismatch between calibration values in the motor and the calibration file or no calibration file found"
            )
            self.calibrate()

        for cam in self.cameras.values():
            cam.connect()

        self.configure()

        # 在任何客户端发送机械臂动作之前，
        # 清除 left shoulder_lift 遗留的旧 Goal_Position。
        self._prime_left_shoulder_lift_goal()
        self._prime_right_shoulder_lift_goal()

        logger.info(f"{self} connected.")

        if self.lift.enabled:
            self.lift.home()
            print("Lift axis homed to 0mm.")
        else:
            print(
                "[lift_axis] disabled: skipping homing; torque stays off "
                "and lift commands are ignored"
            )

    @property
    def is_calibrated(self) -> bool:
        return self.left_bus.is_calibrated

    def calibrate(self) -> None:
        """
        Dual-arm calibration (left arm + chassis on self.left_bus, right arm on self.right_bus):
        - Left arm: position mode → half-turn homing → collect ROM
        - Chassis: no homing; ROM fixed to 0–4095
        - Right arm (if present): position mode → half-turn homing → collect ROM
        - Merge into a single self.calibration, split by bus, write back to both buses, and save
        """
        # If a calibration file already exists: load it and write back, filtering for each bus separately
        if self.calibration:
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, "
                f"or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info("Writing existing calibration to both buses (trim per-bus caches)")

                calib_left = {k: v for k, v in self.calibration.items() if k in self.left_bus.motors}
                self.left_bus.write_calibration(calib_left, cache=False)
                self.left_bus.calibration = calib_left

                if getattr(self, "right_bus", None):
                    calib_right = {k: v for k, v in self.calibration.items() if k in self.right_bus.motors}
                    self.right_bus.write_calibration(calib_right, cache=False)
                    self.right_bus.calibration = calib_right

                return

        logger.info(f"\nRunning calibration of {self} (dual-bus if right_bus present)")

        if not getattr(self, "left_arm_motors", None):
            raise RuntimeError("left_arm_motors is empty; expected names starting with 'left_arm_'")

        self.left_bus.disable_torque(self.left_arm_motors)
        for name in self.left_arm_motors:
            self.left_bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

        input("Move LEFT arm to the middle of its range of motion, then press ENTER...")
        left_homing = self.left_bus.set_half_turn_homings(self.left_arm_motors)  # left arm only

        for wheel in self.base_motors:
            left_homing[wheel] = 0

        motors_left_all = self.left_arm_motors + self.base_motors
        left_full_turn_motor = "arm_left_wrist_roll"
        full_turn_left = [m for m in motors_left_all if m.startswith("base_")]  # three base wheels
        if left_full_turn_motor in motors_left_all:
            full_turn_left.append(left_full_turn_motor)
        unknown_left = [m for m in motors_left_all if m not in full_turn_left]

        print(
            f"Move LEFT arm joints sequentially through full ROM (except '{left_full_turn_motor}'). "
            "Press ENTER to stop..."
        )
        l_mins, l_maxs = self.left_bus.record_ranges_of_motion(unknown_left)
        for m in full_turn_left:
            l_mins[m] = 0
            l_maxs[m] = 4095

        right_homing = {}
        r_mins, r_maxs = {}, {}

        if getattr(self, "right_bus", None) and getattr(self, "right_arm_motors", None):
            self.right_bus.disable_torque(self.right_arm_motors)
            for name in self.right_arm_motors:
                self.right_bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

            input("Move RIGHT arm to the middle of its range of motion, then press ENTER...")
            right_homing = self.right_bus.set_half_turn_homings(self.right_arm_motors)

            right_full_turn_motor = "arm_right_wrist_roll"
            full_turn_right = [right_full_turn_motor] if right_full_turn_motor in self.right_arm_motors else []
            unknown_right = [m for m in self.right_arm_motors if m not in full_turn_right]

            print(
                f"Move RIGHT arm joints sequentially through full ROM (except '{right_full_turn_motor}'). "
                "Press ENTER to stop..."
            )
            r_mins, r_maxs = self.right_bus.record_ranges_of_motion(unknown_right)
            for m in full_turn_right:
                r_mins[m] = 0
                r_maxs[m] = 4095

        # Merge → filter by bus and write back → save as a single file
        self.calibration = {}

        for name, motor in self.left_bus.motors.items():
            self.calibration[name] = MotorCalibration(
                id=motor.id,
                drive_mode=0,
                homing_offset=left_homing.get(name, 0),
                range_min=l_mins.get(name, 0),
                range_max=l_maxs.get(name, 4095),
            )

        if getattr(self, "right_bus", None):
            for name, motor in self.right_bus.motors.items():
                self.calibration[name] = MotorCalibration(
                    id=motor.id,
                    drive_mode=0,
                    homing_offset=right_homing.get(name, 0),
                    range_min=r_mins.get(name, 0),
                    range_max=r_maxs.get(name, 4095),
                )

        # Write back: each bus only writes its own entries to avoid KeyError
        calib_left = {k: v for k, v in self.calibration.items() if k in self.left_bus.motors}
        self.left_bus.write_calibration(calib_left, cache=False)
        self.left_bus.calibration = calib_left

        if getattr(self, "right_bus", None):
            calib_right = {k: v for k, v in self.calibration.items() if k in self.right_bus.motors}
            self.right_bus.write_calibration(calib_right, cache=False)
            self.right_bus.calibration = calib_right

        self._save_calibration()
        print("Calibration saved to", self.calibration_fpath)





    def _prime_shoulder_lift_goal(self, bus, motor: str, label: str) -> None:
        """将 shoulder_lift（ID2）的 Goal_Position 同步为当前 Present_Position。

        避免上一次会话遗留的 Goal_Position 在启动使能扭矩时把肩关节驱动到
        远端/机械止点，造成启动过流。
        """
        if bus is None or motor not in bus.motors:
            return

        present_raw = int(bus.read("Present_Position", motor, normalize=False))
        old_goal_raw = int(bus.read("Goal_Position", motor, normalize=False))
        torque = int(bus.read("Torque_Enable", motor, normalize=False))

        print(
            f"[{label}_LIFT_PRIME] "
            f"torque={torque}, "
            f"present_raw={present_raw}, "
            f"old_goal_raw={old_goal_raw}"
        )

        # 使用原始值写回，避免任何二次换算。
        bus.write(
            "Goal_Position",
            motor,
            present_raw,
            normalize=False,
            num_retry=3,
        )

        verified_goal = int(bus.read("Goal_Position", motor, normalize=False))

        if abs(verified_goal - present_raw) > 2:
            raise RuntimeError(
                f"{label} 侧 shoulder_lift 启动目标同步失败："
                f"present_raw={present_raw}, "
                f"goal_raw={verified_goal}"
            )

        print(f"[{label}_LIFT_PRIME] 已同步 Goal_Position={verified_goal}")

    def _prime_left_shoulder_lift_goal(self) -> None:
        self._prime_shoulder_lift_goal(
            self.left_bus, "arm_left_shoulder_lift", "LEFT"
        )

    def _prime_right_shoulder_lift_goal(self) -> None:
        self._prime_shoulder_lift_goal(
            self.right_bus, "arm_right_shoulder_lift", "RIGHT"
        )


    def configure(self):
        # Set-up arm actuators (position mode)
        # We assume that at connection time, arm is in a rest position,
        # and torque can be safely disabled to run calibration.
        self.left_bus.disable_torque()
        self.left_bus.configure_motors()
        for name in self.left_arm_motors:
            self.left_bus.write(
                "Operating_Mode",
                name,
                OperatingMode.POSITION.value,
            )

            # 按当前硬件交换映射，
            # arm_left_wrist_roll 实际驱动左夹爪。
            p_coefficient = (
                4
                if name == "arm_left_wrist_roll"
                else 16
            )

            self.left_bus.write(
                "P_Coefficient",
                name,
                p_coefficient,
            )
            self.left_bus.write(
                "I_Coefficient",
                name,
                0,
            )
            self.left_bus.write(
                "D_Coefficient",
                name,
                32,
            )

            print(
                f"[MOTOR_CONFIG] {name}: "
                f"P={p_coefficient}, I=0, D=32"
            )

        for name in self.base_motors:
            self.left_bus.write("Operating_Mode", name, OperatingMode.VELOCITY.value)

        #self.left_bus.enable_torque()

        if self.right_bus:
            self.right_bus.disable_torque()
            self.right_bus.configure_motors()
            for name in self.right_arm_motors:
                self.right_bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
                self.right_bus.write("P_Coefficient", name, 16)
                self.right_bus.write("I_Coefficient", name, 0)
                self.right_bus.write("D_Coefficient", name, 32)
            #self.right_bus.enable_torque()

        #self.lift.configure()




    def setup_motors(self) -> None:
        for motor in chain(reversed(self.arm_motors), reversed(self.base_motors)):
            input(f"Connect the controller board to the '{motor}' motor only and press enter.")
            self.left_bus.setup_motor(motor)
            print(f"'{motor}' motor id set to {self.left_bus.motors[motor].id}")

    @staticmethod
    def _degps_to_raw(degps: float) -> int:
        steps_per_deg = 4096.0 / 360.0
        speed_in_steps = degps * steps_per_deg
        speed_int = int(round(speed_in_steps))
        # Cap the value to fit within signed 16-bit range (-32768 to 32767)
        if speed_int > 0x7FFF:
            speed_int = 0x7FFF  # 32767 -> maximum positive value
        elif speed_int < -0x8000:
            speed_int = -0x8000  # -32768 -> minimum negative value
        return speed_int

    @staticmethod
    def _raw_to_degps(raw_speed: int) -> float:
        steps_per_deg = 4096.0 / 360.0
        magnitude = raw_speed
        degps = magnitude / steps_per_deg
        return degps

    def _body_to_wheel_raw(
        self,
        x: float,
        y: float,
        theta: float,
        wheel_radius: float = 0.05,
        base_radius: float = 0.125,
        max_raw: int = 3000,
    ) -> dict:
        """
        Convert desired body-frame velocities into wheel raw commands.

        Parameters:
          x_cmd      : Linear velocity in x (m/s).
          y_cmd      : Linear velocity in y (m/s).
          theta_cmd  : Rotational velocity (deg/s).
          wheel_radius: Radius of each wheel (meters).
          base_radius : Distance from the center of rotation to each wheel (meters).
          max_raw    : Maximum allowed raw command (ticks) per wheel.

        Returns:
          A dictionary with wheel raw commands:
             {"base_left_wheel": value, "base_back_wheel": value, "base_right_wheel": value}.

        Notes:
          - Internally, the method converts theta_cmd to rad/s for the kinematics.
          - The raw command is computed from the wheels angular speed in deg/s
            using _degps_to_raw(). If any command exceeds max_raw, all commands
            are scaled down proportionally.
        """
        # Convert rotational velocity from deg/s to rad/s.
        theta_rad = theta * (np.pi / 180.0)
        # Create the body velocity vector [x, y, theta_rad].
        velocity_vector = np.array([-x, -y, theta_rad])

        # Define the wheel mounting angles with a -90° offset.
        angles = np.radians(np.array([240, 0, 120]) - 90)
        # Build the kinematic matrix: each row maps body velocities to a wheel’s linear speed.
        # The third column (base_radius) accounts for the effect of rotation.
        m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])

        # Compute each wheel’s linear speed (m/s) and then its angular speed (rad/s).
        wheel_linear_speeds = m.dot(velocity_vector)
        wheel_angular_speeds = wheel_linear_speeds / wheel_radius

        # Convert wheel angular speeds from rad/s to deg/s.
        wheel_degps = wheel_angular_speeds * (180.0 / np.pi)

        # Scaling
        steps_per_deg = 4096.0 / 360.0
        raw_floats = [abs(degps) * steps_per_deg for degps in wheel_degps]
        max_raw_computed = max(raw_floats)
        if max_raw_computed > max_raw:
            scale = max_raw / max_raw_computed
            wheel_degps = wheel_degps * scale

        # Convert each wheel’s angular speed (deg/s) to a raw integer.
        wheel_raw = [self._degps_to_raw(deg) for deg in wheel_degps]

        return {
            "base_left_wheel": wheel_raw[0],
            "base_back_wheel": wheel_raw[1],
            "base_right_wheel": wheel_raw[2],
        }

    def _wheel_raw_to_body(
        self,
        left_wheel_speed,
        back_wheel_speed,
        right_wheel_speed,
        wheel_radius: float = 0.05,
        base_radius: float = 0.125,
    ) -> dict[str, Any]:
        """
        Convert wheel raw command feedback back into body-frame velocities.

        Parameters:
          wheel_raw   : Vector with raw wheel commands ("base_left_wheel", "base_back_wheel", "base_right_wheel").
          wheel_radius: Radius of each wheel (meters).
          base_radius : Distance from the robot center to each wheel (meters).

        Returns:
          A dict (x.vel, y.vel, theta.vel) all in m/s
        """

        # Convert each raw command back to an angular speed in deg/s.
        wheel_degps = np.array(
            [
                self._raw_to_degps(left_wheel_speed),
                self._raw_to_degps(back_wheel_speed),
                self._raw_to_degps(right_wheel_speed),
            ]
        )

        # Convert from deg/s to rad/s.
        wheel_radps = wheel_degps * (np.pi / 180.0)
        # Compute each wheel’s linear speed (m/s) from its angular speed.
        wheel_linear_speeds = wheel_radps * wheel_radius

        # Define the wheel mounting angles with a -90° offset.
        angles = np.radians(np.array([240, 0, 120]) - 90)
        m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])

        # Solve the inverse kinematics: body_velocity = M⁻¹ · wheel_linear_speeds.
        m_inv = np.linalg.inv(m)
        velocity_vector = m_inv.dot(wheel_linear_speeds)
        x, y, theta_rad = velocity_vector
        
        theta = theta_rad * (180.0 / np.pi)
        return {
            "x.vel": -x,
            "y.vel": -y,
            "theta.vel": theta,
        }  # m/s and deg/s
    
    def _raw_to_ma(raw):
        try:
            return float(raw) * 6.5
        except Exception:
            return 0.0
        
    def _read_arm_positions_resilient(
        self,
        side: str,
    ) -> dict[str, float]:
        """
        可靠读取一侧机械臂位置。

        单次通信失败：
        - 使用上一帧有效位置；
        - 标记该侧总线降级；
        - send_action 暂停向该侧写入新目标。

        成功读取后自动恢复。连续多次失败才抛出异常，
        避免瞬时 USB/串口抖动直接结束 Host。
        """
        if side == "left":
            bus = self.left_bus
            motors = self.left_arm_motors
        elif side == "right":
            bus = self.right_bus
            motors = self.right_arm_motors
        else:
            raise ValueError(f"Unknown arm side: {side}")

        if bus is None or not motors:
            return {}

        try:
            values = bus.sync_read(
                "Present_Position",
                motors,
            )

            result = {
                name: float(value)
                for name, value in values.items()
            }

            previous_failures = (
                self._arm_pos_comm_fail_count[side]
            )

            self._arm_pos_cache[side] = dict(result)
            self._arm_pos_comm_fail_count[side] = 0
            self._arm_bus_degraded[side] = False

            if self._diagnostics is not None:
                now_mono = time.monotonic()
                for name, value in result.items():
                    previous_t = self._diag_pos_t.get(name)
                    previous_value = self._diag_pos.get(name)
                    if (
                        previous_t is not None
                        and previous_value is not None
                        and 0.0 < now_mono - previous_t <= 1.0
                    ):
                        self._diag_speed[name] = (
                            value - previous_value
                        ) / (now_mono - previous_t)
                    self._diag_pos_t[name] = now_mono
                    self._diag_pos[name] = value

            if previous_failures > 0:
                print(
                    f"[BUS][{side.upper()}_ARM_RECOVERED] "
                    f"位置读取已恢复，"
                    f"此前连续失败 {previous_failures} 次"
                )
                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "arm_pos_recovered",
                        side=side,
                        previous_failures=previous_failures,
                    )

            return result

        except ConnectionError as exc:
            self._arm_pos_comm_fail_count[side] += 1
            failures = self._arm_pos_comm_fail_count[side]
            self._arm_bus_degraded[side] = True

            now = time.monotonic()

            if (
                now
                - self._last_arm_pos_warning_t[side]
                >= 1.0
            ):
                print(
                    f"[BUS][{side.upper()}_ARM_READ_WARN] "
                    f"Present_Position 读取失败 "
                    f"({failures}/"
                    f"{self._arm_pos_comm_fail_limit}): "
                    f"{exc}"
                )
                self._last_arm_pos_warning_t[side] = now
                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "arm_pos_read_failed",
                        side=side,
                        failures=failures,
                        fail_limit=self._arm_pos_comm_fail_limit,
                        error=str(exc),
                    )

            cache = self._arm_pos_cache[side]

            if (
                cache
                and failures
                < self._arm_pos_comm_fail_limit
            ):
                # 返回上一帧状态，但对应侧动作写入会被暂停。
                return dict(cache)

            print(
                f"[BUS][{side.upper()}_ARM_READ_FATAL] "
                f"连续 {failures} 次无法读取机械臂位置"
            )
            if self._diagnostics is not None:
                self._diagnostics.record_event(
                    "arm_pos_read_fatal",
                    side=side,
                    failures=failures,
                )
            raise


    def _read_camera_with_recovery(self, cam_key: str, cam: Any) -> Any:
        """Read one camera and tolerate short USB dropouts.

        - Normal path: return a fresh frame and record recovery if there was an outage.
        - On failure: reuse the last good frame, try to reopen the camera at most once
          per ``_camera_reconnect_interval_s``, and raise ``CameraUnavailableError``
          once the outage exceeds ``_camera_max_stale_s``.
        - A failure before any frame has ever arrived is re-raised immediately.
        """
        now = time.monotonic()
        try:
            if getattr(self.config, "camera_read_mode", "async") == "latest":
                frame = cam.read_latest(max_age_ms=self._camera_latest_max_age_ms)
            else:
                frame = cam.async_read()
        except Exception as exc:
            last_frame = self._camera_last_frame.get(cam_key)
            if last_frame is None:
                raise

            outage_start = self._camera_outage_since.setdefault(cam_key, now)
            stale_s = now - outage_start

            if now - self._camera_last_warn_t.get(cam_key, 0.0) >= 1.0:
                self._camera_last_warn_t[cam_key] = now
                print(
                    f"[CAMERA][STALE] {cam_key}: {type(exc).__name__}"
                    f"（stale {stale_s:.1f}s）；沿用上一帧并尝试重连"
                )
                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "camera_read_failed",
                        camera=cam_key,
                        error=f"{type(exc).__name__}: {exc}",
                        stale_s=stale_s,
                    )

            if stale_s >= self._camera_max_stale_s:
                print(
                    f"[CAMERA][LOST] {cam_key} 连续 {stale_s:.1f}s 无有效画面"
                    f"（{type(exc).__name__}）；停止底盘和升降"
                )
                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "camera_lost", camera=cam_key, stale_s=stale_s
                    )
                with contextlib.suppress(Exception):
                    self.stop_base()
                with contextlib.suppress(Exception):
                    self.lift.stop()
                raise CameraUnavailableError(
                    f"相机 {cam_key} 超过 {self._camera_max_stale_s:.1f}s 无有效画面"
                ) from exc

            if (
                now - self._camera_last_reconnect_t.get(cam_key, 0.0)
                >= self._camera_reconnect_interval_s
            ):
                self._camera_last_reconnect_t[cam_key] = now
                try:
                    if cam.is_connected:
                        cam.disconnect()
                except Exception as disconnect_exc:
                    logger.warning(
                        "[CAMERA][RECOVER] %s disconnect failed: %s",
                        cam_key,
                        disconnect_exc,
                    )
                try:
                    cam.connect(warmup=False)
                    print(f"[CAMERA][RECOVER] {cam_key} 已重新打开")
                except Exception as connect_exc:
                    logger.warning(
                        "[CAMERA][RECOVER] %s reconnect failed: %s",
                        cam_key,
                        connect_exc,
                    )

            return last_frame

        outage_start = self._camera_outage_since.pop(cam_key, None)
        self._camera_last_frame[cam_key] = frame
        if outage_start is not None:
            outage_s = now - outage_start
            print(f"[CAMERA][RECOVERED] {cam_key} 恢复，中断 {outage_s:.1f}s")
            if self._diagnostics is not None:
                self._diagnostics.record_event(
                    "camera_recovered", camera=cam_key, outage_s=outage_s
                )
        return frame

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        # Read actuators position for arm and vel for base
        loop_start = time.perf_counter()
        # arm_pos = self.left_bus.sync_read("Present_Position", self.arm_motors)

        #print(f"Left arm motors: {self.left_arm_motors}, Right arm motors: {self.right_arm_motors}")  # debug
        left_pos = self._read_arm_positions_resilient(
            "left"
        )
        t_left_end = time.perf_counter()

        base_wheel_vel = self.left_bus.sync_read("Present_Velocity", self.base_motors)

        base_vel = self._wheel_raw_to_body(
            base_wheel_vel["base_left_wheel"],
            base_wheel_vel["base_back_wheel"],
            base_wheel_vel["base_right_wheel"],
        )
        t_base_end = time.perf_counter()

        right_pos = self._read_arm_positions_resilient(
            "right"
        )
        t_right_end = time.perf_counter()

        left_arm_state = {f"{k}.pos": v for k, v in left_pos.items()}
        right_arm_state = {f"{k}.pos": v for k, v in right_pos.items()}

        obs_dict = {**left_arm_state, **right_arm_state,**base_vel}
        self.lift.contribute_observation(obs_dict)
        t_lift_end = time.perf_counter()
        #print(f"Observation dict so far: {obs_dict}")  # debug

        if self._diagnostics is not None:
            now_mono = time.monotonic()
            self._diag_base_vel_raw = {
                name: float(value) for name, value in base_wheel_vel.items()
            }

            lift_height = obs_dict.get("lift_axis.height_mm")
            lift_velocity = obs_dict.get("lift_axis.vel")
            if lift_velocity is not None:
                try:
                    self._diag_lift_vel_raw = float(lift_velocity)
                except (TypeError, ValueError):
                    self._diag_lift_vel_raw = None
            if lift_height is not None:
                lift_height = float(lift_height)
                previous_t = self._diag_lift_height_t
                previous_height = self._diag_lift_height_mm
                if (
                    previous_t is not None
                    and previous_height is not None
                    and 0.0 < now_mono - previous_t <= 1.0
                ):
                    self._diag_lift_speed_mm_s = (
                        lift_height - previous_height
                    ) / (now_mono - previous_t)
                self._diag_lift_height_mm = lift_height
                self._diag_lift_height_t = now_mono

        dt_ms = (time.perf_counter() - loop_start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # ============================================================
        # 电流保护：独立限频，避免每个 observation 周期
        # 都对左右总线执行一次全电机 Present_Current 读取。
        # ============================================================
        current_poll_now = time.monotonic()
        poll_interval_s = current_poll_now - self._last_current_poll_t
        current_read_ms = None

        if (
            poll_interval_s
            >= self._current_poll_interval_s
        ):
            self._last_current_poll_t = current_poll_now

            try:
                self.read_and_check_currents(
                    limit_ma=2000,
                    print_currents=True,
                    poll_interval_s=poll_interval_s,
                )
                current_read_ms = self._diag_current_read_ms

                # 本轮成功后清除通信失败计数。
                if self._current_comm_fail_count > 0:
                    print(
                        "[BUS][RECOVERED] "
                        "电流状态读取已恢复"
                    )
                    if self._diagnostics is not None:
                        self._diagnostics.record_event(
                            "current_read_recovered",
                            previous_failures=self._current_comm_fail_count,
                        )

                self._current_comm_fail_count = 0

            except ConnectionError as exc:
                self._current_comm_fail_count += 1

                print(
                    "[BUS][CURRENT_READ_WARN] "
                    f"电流状态包异常 "
                    f"({self._current_comm_fail_count}/"
                    f"{self._current_comm_fail_limit}): "
                    f"{exc}"
                )
                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "current_read_failed",
                        failures=self._current_comm_fail_count,
                        fail_limit=self._current_comm_fail_limit,
                        error=str(exc),
                    )

                # 一次错误可能只是瞬时损坏包；
                # 连续多次失败才认为总线已经不可靠。
                if (
                    self._current_comm_fail_count
                    >= self._current_comm_fail_limit
                ):
                    print(
                        "[BUS][CURRENT_READ_FATAL] "
                        "连续多次无法可靠读取电流，"
                        "停止底盘并退出 Host"
                    )
                    if self._diagnostics is not None:
                        self._diagnostics.record_event(
                            "current_read_fatal",
                            failures=self._current_comm_fail_count,
                            error=str(exc),
                        )

                    try:
                        self.stop_base()
                    except Exception:
                        pass

                    raise

        # Capture images from cameras
        camera_ms: dict[str, float] = {}
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = self._read_camera_with_recovery(cam_key, cam)
            dt_ms = (time.perf_counter() - start) * 1e3
            camera_ms[cam_key] = dt_ms
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        if self._diagnostics is not None:
            self._diagnostics.record_loop(
                loop_kind="robot",
                loop_ms=(time.perf_counter() - loop_start) * 1e3,
                arm_left_ms=(t_left_end - loop_start) * 1e3,
                base_ms=(t_base_end - t_left_end) * 1e3,
                arm_right_ms=(t_right_end - t_base_end) * 1e3,
                lift_ms=(t_lift_end - t_right_end) * 1e3,
                current_poll_ms=current_read_ms,
                cameras_ms=camera_ms,
                cameras_total_ms=sum(camera_ms.values()),
                send_action_ms=self._diag_send_action_ms,
                arm_left_degraded=self._arm_bus_degraded.get("left", False),
                arm_right_degraded=self._arm_bus_degraded.get("right", False),
            )
            self._diag_send_action_ms = None

        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Command AlohaMini to move to a target joint configuration.

        The relative action magnitude may be clipped depending on the configuration parameter
        `max_relative_target`. In this case, the action sent differs from original action.
        Thus, this function always returns the action actually sent.

        Raises:
            RobotDeviceNotConnectedError: if robot is not connected.

        Returns:
            np.ndarray: the action sent to the motors, potentially clipped.
        """
        send_start = time.perf_counter()
        # arm_goal_pos = {k: v for k, v in action.items() if k.endswith(".pos")}
        left_pos  = {k: v for k, v in action.items() if k.endswith(".pos") and k.startswith("arm_left_")}
        right_pos = {k: v for k, v in action.items() if k.endswith(".pos") and k.startswith("arm_right_")}

        # 某侧位置读取正在降级时，不向该侧继续写新目标。
        # 舵机维持此前目标，等待通信恢复。
        if self._arm_bus_degraded.get("left", False):
            left_pos = {}

        if self._arm_bus_degraded.get("right", False):
            right_pos = {}


        base_goal_vel = {k: v for k, v in action.items() if k.endswith(".vel")}

        base_wheel_goal_vel = self._body_to_wheel_raw(
            base_goal_vel["x.vel"], base_goal_vel["y.vel"], base_goal_vel["theta.vel"]
        )

        # Cap goal position when too far away from present position.
        # /!\ Slower fps expected due to reading from the follower.
        # if self.config.max_relative_target is not None:
        #     present_pos = self.left_bus.sync_read("Present_Position", self.arm_motors)
        #     goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in arm_goal_pos.items()}
        #     arm_safe_goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
        #     arm_goal_pos = arm_safe_goal_pos

        if getattr(
            self,
            "_lift_fault_latched",
            False,
        ):
            # 升降过流锁存后，忽略新的升降命令。
            action = dict(action)
            action.pop(
                "lift_axis.height_mm",
                None,
            )
            action["lift_axis.vel"] = 0

        self.lift.apply_action(action)

        if left_pos and self.config.max_relative_target is not None:
            present_left = self._arm_pos_cache["left"]
            if not present_left:
                present_left = self._read_arm_positions_resilient(
                    "left"
                )
            gp_left = {
                k: (
                    v,
                    present_left[k.replace(".pos", "")],
                )
                for k, v in left_pos.items()
            }
            left_pos = ensure_safe_goal_position(
                gp_left,
                self.config.max_relative_target,
            )

        if self.right_bus and right_pos and self.config.max_relative_target is not None:
            present_right = self._arm_pos_cache["right"]
            if not present_right:
                present_right = self._read_arm_positions_resilient(
                    "right"
                )
            gp_right = {
                k: (
                    v,
                    present_right[k.replace(".pos", "")],
                )
                for k, v in right_pos.items()
            }
            right_pos = ensure_safe_goal_position(
                gp_right,
                self.config.max_relative_target,
            )


        # Send goal position to the actuators
        # arm_goal_pos_raw = {k.replace(".pos", ""): v for k, v in arm_goal_pos.items()}
        # self.left_bus.sync_write("Goal_Position", arm_goal_pos_raw)
        # self.left_bus.sync_write("Goal_Velocity", base_wheel_goal_vel)

        # return {**arm_goal_pos, **base_goal_vel}

        #print(f"[{filename}:{lineno}]Sending left_pos:{left_pos}, right_pos:{right_pos}, base_wheel_goal_vel:{base_wheel_goal_vel}")  # debug
    
        if left_pos:
            left_commands = {
                key.replace(".pos", ""): value
                for key, value in left_pos.items()
            }

            # shoulder_lift（ID2）单独使用可靠写入。
            # write() 会等待状态包，避免无确认群写丢包后
            # 继续保留旧 Goal_Position。
            left_lift_target = left_commands.pop(
                "arm_left_shoulder_lift",
                None,
            )

            if left_lift_target is not None:
                self.left_bus.write(
                    "Goal_Position",
                    "arm_left_shoulder_lift",
                    left_lift_target,
                    normalize=True,
                    num_retry=3,
                )

            # 其余左臂关节保持原来的高频群写。
            # sign=0 的故障 ID6 不会出现在 left_pos 中。
            if left_commands:
                self.left_bus.sync_write(
                    "Goal_Position",
                    left_commands,
                    normalize=True,
                )
        if self.right_bus and right_pos:
            self.right_bus.sync_write("Goal_Position", {k.replace(".pos", ""): v for k, v in right_pos.items()})
        self.left_bus.sync_write("Goal_Velocity", base_wheel_goal_vel)

        if self._diagnostics is not None:
            now_mono = time.monotonic()
            for key, value in left_pos.items():
                self._record_diag_goal(key.replace(".pos", ""), value, "normalized", now_mono)
            for key, value in right_pos.items():
                self._record_diag_goal(key.replace(".pos", ""), value, "normalized", now_mono)
            for wheel_name, value in base_wheel_goal_vel.items():
                self._record_diag_goal(wheel_name, value, "wheel_vel", now_mono)
            if "lift_axis.height_mm" in action:
                self._record_diag_goal(
                    "lift_axis", action["lift_axis.height_mm"], "height_mm", now_mono
                )
            elif "lift_axis.vel" in action:
                self._record_diag_goal("lift_axis", action["lift_axis.vel"], "vel", now_mono)

        lift_sent = {k: v for k, v in action.items() if k.startswith("lift_axis.")}
        if self._diagnostics is not None:
            self._diag_send_action_ms = (time.perf_counter() - send_start) * 1e3
        return {**left_pos, **right_pos, **base_goal_vel, **lift_sent}

    def _record_diag_goal(self, name: str, value, unit: str, now_mono: float) -> None:
        try:
            goal = float(value)
        except (TypeError, ValueError):
            return
        self._diag_goal[name] = goal
        self._diag_goal_t[name] = now_mono
        self._diag_goal_unit[name] = unit


    def stop_base(self):
        self.left_bus.sync_write("Goal_Velocity", dict.fromkeys(self.base_motors, 0), num_retry=0)
        logger.info("Base motors stopped")

    def stop_motion(self):
        """立即停止底盘和升降轴。"""
        self.stop_base()

        try:
            self.lift.stop()
            logger.info("Lift axis stopped")
        except Exception as exc:
            logger.warning(
                "Failed to stop lift axis: %s",
                exc,
            )

    def read_and_check_currents(
        self,
        limit_ma,
        print_currents,
        poll_interval_s: float | None = None,
    ):
        """读取电流并执行过流保护。

        阶段一诊断开启时额外记录每电机读数与时序；
        保护判定本身不受影响。
        """

        read_start = time.perf_counter()

        left_current_counts = self.left_bus.sync_read(
            "Present_Current",
            list(self.left_bus.motors.keys()),
            normalize=False,
        )

        right_current_counts = {}
        if getattr(self, "right_bus", None):
            right_current_counts = self.right_bus.sync_read(
                "Present_Current",
                list(self.right_bus.motors.keys()),
                normalize=False,
            )

        current_read_ms = (time.perf_counter() - read_start) * 1e3
        self._diag_current_read_ms = current_read_ms

        currents_ma = {
            name: abs(count) * STS_CURRENT_MA_PER_COUNT
            for name, count in chain(left_current_counts.items(), right_current_counts.items())
        }

        if not hasattr(self, "_overcurrent_count"):
            self._overcurrent_count = {}

        # 优先沿用当前版本已有设置；没有时使用连续 3 次。
        trip_n = max(
            1,
            int(
                getattr(
                    self,
                    "_overcurrent_trip_n",
                    3,
                )
            ),
        )

        now = time.monotonic()
        last_log = float(
            getattr(
                self,
                "_last_currents_log_t",
                0.0,
            )
        )

        if (
            print_currents
            and now - last_log >= 1.0
        ):
            left_arr = [int(currents_ma[name]) for name in left_current_counts]

            print(
                f"[Currents][left_bus] "
                f"{left_arr}"
            )

            if right_current_counts:
                right_arr = [int(currents_ma[name]) for name in right_current_counts]

                print(
                    f"[Currents][right_bus] "
                    f"{right_arr}"
                )

            self._last_currents_log_t = now

        non_lift_trip = None

        for name, current_ma in currents_ma.items():
            # 升降故障已经锁存后，不再重复累计和刷屏。
            if (
                name == "lift_axis"
                and getattr(
                    self,
                    "_lift_fault_latched",
                    False,
                )
            ):
                self._overcurrent_count[name] = 0
                continue

            if current_ma > limit_ma:
                self._overcurrent_count[name] = (
                    self._overcurrent_count.get(
                        name,
                        0,
                    )
                    + 1
                )

                print(
                    f"[Overcurrent] {name}: "
                    f"{current_ma:.1f} mA > "
                    f"{limit_ma:.1f} mA "
                    f"({self._overcurrent_count[name]}"
                    f"/{trip_n})"
                )
            else:
                self._overcurrent_count[name] = 0

            if (
                self._overcurrent_count[name]
                < trip_n
            ):
                continue

            if name == "lift_axis":
                print(
                    "[Overcurrent][LIFT] "
                    f"{current_ma:.1f} mA，"
                    "停止并锁存升降轴；"
                    "Host 重启前禁止再次运动"
                )

                if self._diagnostics is not None:
                    self._diagnostics.record_event(
                        "lift_fault_latched",
                        motor_name=name,
                        ma=current_ma,
                        limit_ma=limit_ma,
                        consecutive=self._overcurrent_count[name],
                    )

                self._lift_fault_latched = True
                self._overcurrent_count[name] = 0

                try:
                    self.lift.stop()
                except Exception as exc:
                    print(
                        "[Overcurrent][LIFT] "
                        f"停止失败：{exc}"
                    )

                continue

            non_lift_trip = (
                name,
                current_ma,
                self._overcurrent_count[name],
            )
            break

        if non_lift_trip is not None:
            name, current_ma, count = non_lift_trip

            print(
                f"[Overcurrent] {name}: "
                f"{current_ma:.1f} mA > "
                f"{limit_ma:.1f} mA "
                f"for {count} consecutive reads, "
                "disconnecting!"
            )

            if self._diagnostics is not None:
                self._record_current_diagnostics(
                    left_current_counts=left_current_counts,
                    right_current_counts=right_current_counts,
                    currents_ma=currents_ma,
                    limit_ma=limit_ma,
                    current_read_ms=current_read_ms,
                    poll_interval_s=poll_interval_s,
                    now_mono=now,
                )
                self._diagnostics.record_event(
                    "overcurrent_trip",
                    motor_name=name,
                    ma=current_ma,
                    limit_ma=limit_ma,
                    consecutive=count,
                )

            try:
                self.stop_motion()
            except Exception:
                pass

            try:
                self.disconnect()
            except Exception as exc:
                print(
                    "[Overcurrent] "
                    f"disconnect error: {exc}"
                )

            sys.exit(1)

        if self._diagnostics is not None:
            self._record_current_diagnostics(
                left_current_counts=left_current_counts,
                right_current_counts=right_current_counts,
                currents_ma=currents_ma,
                limit_ma=limit_ma,
                current_read_ms=current_read_ms,
                poll_interval_s=poll_interval_s,
                now_mono=now,
            )

        return {name: round(current_ma, 1) for name, current_ma in currents_ma.items()}

    def _record_current_diagnostics(
        self,
        *,
        left_current_counts: dict[str, int],
        right_current_counts: dict[str, int],
        currents_ma: dict[str, float],
        limit_ma: float,
        current_read_ms: float,
        poll_interval_s: float | None,
        now_mono: float,
    ) -> None:
        poll_interval_ms = (
            poll_interval_s * 1e3 if poll_interval_s is not None else None
        )
        buses = (
            ("left", getattr(self, "left_bus", None), left_current_counts),
            ("right", getattr(self, "right_bus", None), right_current_counts),
        )

        for bus_name, bus, counts in buses:
            if bus is None or not counts:
                continue

            for motor_name, raw_count in counts.items():
                current_ma = currents_ma.get(motor_name)
                if current_ma is None:
                    continue

                motor = bus.motors.get(motor_name)
                pos = None
                pos_unit = None
                pos_age_ms = None
                pos_fresh = None
                speed = None
                speed_unit = None
                raw_velocity = None

                if motor_name == "lift_axis":
                    pos = self._diag_lift_height_mm
                    pos_unit = "height_mm"
                    if self._diag_lift_height_t is not None:
                        pos_age_ms = (now_mono - self._diag_lift_height_t) * 1e3
                    pos_fresh = pos_age_ms is not None and pos_age_ms <= 1000.0
                    speed = self._diag_lift_speed_mm_s
                    speed_unit = "mm_s"
                    raw_velocity = self._diag_lift_vel_raw
                elif motor_name.startswith("arm_"):
                    pos = self._diag_pos.get(motor_name)
                    pos_unit = "normalized"
                    pos_t = self._diag_pos_t.get(motor_name)
                    if pos_t is not None:
                        pos_age_ms = (now_mono - pos_t) * 1e3
                    pos_fresh = (
                        pos_age_ms is not None
                        and pos_age_ms <= 1000.0
                        and not self._arm_bus_degraded.get(bus_name, False)
                    )
                    speed = self._diag_speed.get(motor_name)
                    speed_unit = "normalized_s"
                else:
                    raw_velocity = self._diag_base_vel_raw.get(motor_name)

                goal = self._diag_goal.get(motor_name)
                goal_unit = None
                goal_age_ms = None
                goal_error = None
                if goal is not None:
                    goal_unit = self._diag_goal_unit.get(motor_name)
                    goal_t = self._diag_goal_t.get(motor_name)
                    if goal_t is not None:
                        goal_age_ms = (now_mono - goal_t) * 1e3
                    if pos is not None and goal_unit == pos_unit:
                        goal_error = goal - pos

                self._diagnostics.record_current(
                    bus=bus_name,
                    motor_id=getattr(motor, "id", None),
                    motor_name=motor_name,
                    model=getattr(motor, "model", None),
                    counts=int(raw_count),
                    ma=float(current_ma),
                    limit_ma=float(limit_ma),
                    consecutive=int(self._overcurrent_count.get(motor_name, 0)),
                    over_limit=bool(current_ma > limit_ma),
                    current_read_ms=current_read_ms,
                    poll_interval_ms=poll_interval_ms,
                    pos=pos,
                    pos_unit=pos_unit,
                    pos_age_ms=pos_age_ms,
                    pos_fresh=pos_fresh,
                    goal=goal,
                    goal_unit=goal_unit,
                    goal_age_ms=goal_age_ms,
                    goal_error=goal_error,
                    speed=speed,
                    speed_unit=speed_unit,
                    raw_velocity=raw_velocity,
                )

    def disconnect(self):
        # 任一总线或相机失败都不能阻止其余资源释放：
        # 否则一条已经失联的总线会掩盖原始错误，并让进程带着未关闭
        # 的线程/端口退出（表现为 terminate called without an active exception）。
        try:
            self.stop_motion()
        except Exception as exc:
            logger.warning("Failed to stop motion on disconnect: %s", exc)

        for label, bus in (("left", self.left_bus), ("right", self.right_bus)):
            if bus is None:
                continue
            try:
                bus.disconnect(self.config.disable_torque_on_disconnect)
            except Exception as exc:
                logger.warning("Failed to disconnect %s bus: %s", label, exc)
                port_handler = getattr(bus, "port_handler", None)
                if port_handler is not None:
                    with contextlib.suppress(Exception):
                        port_handler.closePort()

        for cam_key, cam in self.cameras.items():
            try:
                cam.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect camera %s: %s", cam_key, exc)

        if self._diagnostics is not None:
            self._diagnostics.close()

        logger.info(f"{self} disconnected.")
