#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quest_arm_full_bridge.py

Quest/Unity UDP -> AlohaMini 右臂完整控制桥接脚本。

当前控制：
1. shoulder_pan       手柄左右平移
2. shoulder_lift      手柄上下平移
3. elbow_flex         手柄前后平移
4. wrist_flex         默认用 roll 旋转控制
5. wrist_yaw          默认用 yaw 旋转控制
6. wrist_roll         默认用 pitch 旋转控制
7. gripper            可选，默认不开启，需要 --enable-gripper

重要映射：
你已经确认右腕旋转和夹爪源码 key 存在反向关系，所以本脚本默认采用桥接层修正：
- 实际 wrist_roll 使用 key: arm_right_gripper.pos
- 实际 gripper    使用 key: arm_right_wrist_roll.pos

不要改 lerobot 源码，在本脚本参数里修正即可。

操作方式：
- 按住右手 grip：允许机械臂 6 个关节跟随手柄增量移动
- 松开右手 grip：机械臂保持当前目标
- 右 trigger：可选控制夹爪，需要加 --enable-gripper

运行前：
终端 1：
python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2

终端 2：
python examples/alohamini/quest_arm_full_bridge.py \
  --listen-host 0.0.0.0 \
  --listen-port 5005 \
  --remote-ip 127.0.0.1 \
  --robot-model alohamini2 \
  --hand right \
  --fps 10 \
  --pos-scale 80 \
  --rot-scale 120 \
  --safe-pan 60 \
  --safe-lift 45 \
  --safe-elbow 45 \
  --safe-wrist-flex 60 \
  --safe-wrist-yaw 60 \
  --safe-wrist-roll 20 \
  --max-step-arm 4 \
  --max-step-wrist 3 \
  --max-step-wrist-roll 1
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig


Vec3 = Tuple[float, float, float]


# ============================================================
# 基础工具
# ============================================================

def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def get_float(payload: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(payload.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def make_robot_config(remote_ip: str, robot_model: str) -> LeKiwiClientConfig:
    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="quest_arm_safe_bridge",
            robot_model=robot_model,
        )
    except TypeError:
        # 兼容旧版配置类。
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="quest_arm_safe_bridge",
        )


def build_safe_action_from_observation(
    robot: LeKiwiClient,
    observation: Dict[str, Any],
) -> Dict[str, float]:
    """
    用当前 observation 填充完整 action，拒绝用 0 猜测缺失关节。

    受控机械臂关节会在后面被固定目标覆盖；底盘与速度型升降指令清零。
    """
    action: Dict[str, float] = {}
    missing: list[str] = []

    for key in robot.action_features.keys():
        if key not in observation:
            missing.append(key)
        else:
            action[key] = float(observation[key])

    if missing:
        raise RuntimeError(
            "Action/observation keys 不一致，拒绝用 0.0 填充。"
            f" 缺失键：{missing}"
        )

    for key in ("x.vel", "y.vel", "theta.vel", "lift_axis.vel"):
        if key in action:
            action[key] = 0.0

    return action


def quat_to_euler(x: float, y: float, z: float, w: float) -> Vec3:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def angle_delta(current: float, previous: float) -> float:
    delta = current - previous
    while delta > math.pi:
        delta -= 2.0 * math.pi
    while delta < -math.pi:
        delta += 2.0 * math.pi
    return delta


def select_axis_delta(
    axis: str,
    delta_roll: float,
    delta_pitch: float,
    delta_yaw: float,
) -> float:
    if axis == "roll":
        return delta_roll
    if axis == "pitch":
        return delta_pitch
    if axis == "yaw":
        return delta_yaw
    raise ValueError(f"非法旋转轴：{axis}")


# ============================================================
# 左右侧配置
# ============================================================

@dataclass(frozen=True)
class ArmSideConfig:
    side: str
    quest_prefix: str
    arm_prefix: str

    enable_key: str
    trigger_key: str

    x_key: str
    y_key: str
    z_key: str
    qx_key: str
    qy_key: str
    qz_key: str
    qw_key: str

    pan_key: str
    lift_key: str
    elbow_key: str
    wrist_flex_key: str
    wrist_yaw_key: str
    wrist_roll_key: str
    gripper_key: str


def make_arm_side_config(args: argparse.Namespace) -> ArmSideConfig:
    side = args.hand
    quest_prefix = "r" if side == "right" else "l"
    arm_prefix = f"arm_{side}"

    if side == "right":
        # 右侧已通过真机确认 action key 交换。
        default_wrist_roll_key = "arm_right_gripper.pos"
        default_gripper_key = "arm_right_wrist_roll.pos"
    else:
        # 左侧真机测试确认同样存在键位交换
        # 实际 wrist_roll 使用 gripper 命名的 key
        # 实际 gripper 使用 wrist_roll 命名的 key
        default_wrist_roll_key = "arm_left_wrist_roll.pos"
        default_gripper_key = "arm_left_gripper.pos"

    return ArmSideConfig(
        side=side,
        quest_prefix=quest_prefix,
        arm_prefix=arm_prefix,
        enable_key=args.enable_key or f"{quest_prefix}_grip",
        trigger_key=args.gripper_trigger_key or f"{quest_prefix}_trigger",
        x_key=f"{quest_prefix}_x",
        y_key=f"{quest_prefix}_y",
        z_key=f"{quest_prefix}_z",
        qx_key=f"{quest_prefix}_rx",
        qy_key=f"{quest_prefix}_ry",
        qz_key=f"{quest_prefix}_rz",
        qw_key=f"{quest_prefix}_rw",
        pan_key=args.pan_key or f"{arm_prefix}_shoulder_pan.pos",
        lift_key=args.lift_key or f"{arm_prefix}_shoulder_lift.pos",
        elbow_key=args.elbow_key or f"{arm_prefix}_elbow_flex.pos",
        wrist_flex_key=args.wrist_flex_key or f"{arm_prefix}_wrist_flex.pos",
        wrist_yaw_key=args.wrist_yaw_key or f"{arm_prefix}_wrist_yaw.pos",
        wrist_roll_key=args.wrist_roll_key or default_wrist_roll_key,
        gripper_key=args.gripper_key or default_gripper_key,
    )


def apply_side_config_to_args(
    args: argparse.Namespace,
    side: ArmSideConfig,
) -> None:
    args.enable_key = side.enable_key
    args.gripper_trigger_key = side.trigger_key
    args.pan_key = side.pan_key
    args.lift_key = side.lift_key
    args.elbow_key = side.elbow_key
    args.wrist_flex_key = side.wrist_flex_key
    args.wrist_yaw_key = side.wrist_yaw_key
    args.wrist_roll_key = side.wrist_roll_key
    args.gripper_key = side.gripper_key


def print_side_config(side: ArmSideConfig) -> None:
    print("=" * 68)
    print(f"[SIDE] 当前控制侧：{side.side}")
    print(f"[SIDE] Quest 前缀：{side.quest_prefix}")
    print(f"[SIDE] Grip：{side.enable_key}")
    print(f"[SIDE] Trigger：{side.trigger_key}")
    print(f"[SIDE] shoulder_pan：{side.pan_key}")
    print(f"[SIDE] shoulder_lift：{side.lift_key}")
    print(f"[SIDE] elbow_flex：{side.elbow_key}")
    print(f"[SIDE] wrist_flex：{side.wrist_flex_key}")
    print(f"[SIDE] wrist_yaw：{side.wrist_yaw_key}")
    print(f"[SIDE] wrist_roll：{side.wrist_roll_key}")
    print(f"[SIDE] gripper：{side.gripper_key}")
    print("=" * 68)


# ============================================================
# 关节与夹爪控制器
# ============================================================

@dataclass
class JointTarget:
    name: str
    key: str
    target: float
    min_value: float
    max_value: float
    max_step: float
    warning_margin: float = 0.0

    # 只读诊断计数：统计每帧增量被 max_step 截断的比例，以及实际应用量。
    debug_calls: int = field(default=0, init=False, repr=False)
    debug_clamped: int = field(default=0, init=False, repr=False)
    debug_requested: float = field(default=0.0, init=False, repr=False)
    debug_applied: float = field(default=0.0, init=False, repr=False)

    def apply_delta(self, delta: float) -> None:
        requested = float(delta)
        before = self.target
        delta = clamp(requested, -self.max_step, self.max_step)

        if delta > 0.0:
            distance = self.max_value - self.target
            if distance <= 0.0:
                delta = 0.0
            elif self.warning_margin > 0.0 and distance < self.warning_margin:
                delta *= max(0.15, distance / self.warning_margin)

        elif delta < 0.0:
            distance = self.target - self.min_value
            if distance <= 0.0:
                delta = 0.0
            elif self.warning_margin > 0.0 and distance < self.warning_margin:
                delta *= max(0.15, distance / self.warning_margin)

        self.target = clamp(
            self.target + delta,
            self.min_value,
            self.max_value,
        )

        self.debug_calls += 1
        self.debug_requested += abs(requested)
        self.debug_applied += abs(self.target - before)
        if abs(requested) > self.max_step + 1e-9:
            self.debug_clamped += 1

    def reset_debug(self) -> None:
        self.debug_calls = 0
        self.debug_clamped = 0
        self.debug_requested = 0.0
        self.debug_applied = 0.0

    def debug_summary(self) -> dict[str, float]:
        calls = self.debug_calls
        return {
            "calls": float(calls),
            "clamp_pct": (100.0 * self.debug_clamped / calls) if calls else 0.0,
            "requested": self.debug_requested,
            "applied": self.debug_applied,
        }

    def capture(self, observation: Dict[str, Any]) -> None:
        if self.key not in observation:
            raise RuntimeError(f"冻结失败，observation 缺少：{self.key}")

        # 冻结瞬间允许使用真实位置；保持阶段不再重复捕获。
        self.target = float(observation[self.key])

    def boundary_state(self) -> str:
        lower_distance = self.target - self.min_value
        upper_distance = self.max_value - self.target

        if lower_distance <= 0.0:
            return "AT_MIN"
        if upper_distance <= 0.0:
            return "AT_MAX"
        if self.warning_margin > 0.0:
            if lower_distance < self.warning_margin:
                return "NEAR_MIN"
            if upper_distance < self.warning_margin:
                return "NEAR_MAX"
        return "NORMAL"


class FullArmController:
    def __init__(
        self,
        *,
        pan: JointTarget,
        lift: JointTarget,
        elbow: JointTarget,
        wrist_flex: JointTarget,
        wrist_yaw: JointTarget,
        wrist_roll: JointTarget,
        pos_scale: float,
        rot_scale: float,
        sign_pan: float,
        sign_lift: float,
        sign_elbow: float,
        sign_wrist_flex: float,
        sign_wrist_yaw: float,
        sign_wrist_roll: float,
        wrist_flex_axis: str,
        wrist_yaw_axis: str,
        wrist_roll_axis: str,
    ) -> None:
        self.pan = pan
        self.lift = lift
        self.elbow = elbow
        self.wrist_flex = wrist_flex
        self.wrist_yaw = wrist_yaw
        self.wrist_roll = wrist_roll

        self.pos_scale = float(pos_scale)
        self.rot_scale = float(rot_scale)

        self.sign_pan = float(sign_pan)
        self.sign_lift = float(sign_lift)
        self.sign_elbow = float(sign_elbow)
        self.sign_wrist_flex = float(sign_wrist_flex)
        self.sign_wrist_yaw = float(sign_wrist_yaw)
        self.sign_wrist_roll = float(sign_wrist_roll)

        self.wrist_flex_axis = wrist_flex_axis
        self.wrist_yaw_axis = wrist_yaw_axis
        self.wrist_roll_axis = wrist_roll_axis

        self.last_pos: Optional[Vec3] = None
        self.last_euler: Optional[Vec3] = None
        self.was_enabled = False

    @property
    def joints(self) -> Tuple[JointTarget, ...]:
        return (
            self.pan,
            self.lift,
            self.elbow,
            self.wrist_flex,
            self.wrist_yaw,
            self.wrist_roll,
        )

    def reset_hand_reference(self) -> None:
        self.was_enabled = False
        self.last_pos = None
        self.last_euler = None

    def capture_hold_targets(self, observation: Dict[str, Any]) -> None:
        for joint in self.joints:
            joint.capture(observation)
        self.reset_hand_reference()

    def update(self, position: Vec3, euler: Vec3, enabled: bool) -> None:
        if not enabled:
            self.reset_hand_reference()
            return

        # Grip 第一次按下只建立参考姿态，不产生关节增量。
        if not self.was_enabled or self.last_pos is None or self.last_euler is None:
            self.last_pos = position
            self.last_euler = euler
            self.was_enabled = True
            return

        last_x, last_y, last_z = self.last_pos
        current_x, current_y, current_z = position

        last_roll, last_pitch, last_yaw = self.last_euler
        current_roll, current_pitch, current_yaw = euler

        delta_x = current_x - last_x
        delta_y = current_y - last_y
        delta_z = current_z - last_z

        delta_roll = angle_delta(current_roll, last_roll)
        delta_pitch = angle_delta(current_pitch, last_pitch)
        delta_yaw = angle_delta(current_yaw, last_yaw)

        self.last_pos = position
        self.last_euler = euler

        self.pan.apply_delta(self.sign_pan * delta_x * self.pos_scale)
        self.lift.apply_delta(self.sign_lift * delta_y * self.pos_scale)
        self.elbow.apply_delta(self.sign_elbow * delta_z * self.pos_scale)

        flex_delta = select_axis_delta(
            self.wrist_flex_axis,
            delta_roll,
            delta_pitch,
            delta_yaw,
        )
        yaw_delta = select_axis_delta(
            self.wrist_yaw_axis,
            delta_roll,
            delta_pitch,
            delta_yaw,
        )
        roll_delta = select_axis_delta(
            self.wrist_roll_axis,
            delta_roll,
            delta_pitch,
            delta_yaw,
        )

        self.wrist_flex.apply_delta(
            self.sign_wrist_flex * flex_delta * self.rot_scale
        )
        self.wrist_yaw.apply_delta(
            self.sign_wrist_yaw * yaw_delta * self.rot_scale
        )
        self.wrist_roll.apply_delta(
            self.sign_wrist_roll * roll_delta * self.rot_scale
        )

    def targets(self) -> Dict[str, float]:
        return {joint.key: float(joint.target) for joint in self.joints}

    def debug_summary(self) -> Dict[str, dict[str, float]]:
        return {joint.name: joint.debug_summary() for joint in self.joints}

    def reset_debug(self) -> None:
        for joint in self.joints:
            joint.reset_debug()
    
    def active_targets(self) -> Dict[str, float]:
        """
        只返回真正启用的关节。

        sign=0 表示该关节不参与本次控制，
        不应继续向对应电机重复写入目标。
        """

        joint_sign_pairs = (
            (self.pan, self.sign_pan),
            (self.lift, self.sign_lift),
            (self.elbow, self.sign_elbow),
            (
                self.wrist_flex,
                self.sign_wrist_flex,
            ),
            (
                self.wrist_yaw,
                self.sign_wrist_yaw,
            ),
            (
                self.wrist_roll,
                self.sign_wrist_roll,
            ),
        )

        return {
            joint.key: float(joint.target)
            for joint, sign in joint_sign_pairs
            if abs(sign) > 1e-9
        }

    def debug(self) -> str:
        return ", ".join(
            f"{joint.name}={joint.target:.3f}" for joint in self.joints
        )

    def print_limit_state(self) -> None:
        print(
            "[LIMIT] "
            f"pan={self.pan.boundary_state()} "
            f"lift={self.lift.boundary_state()} "
            f"elbow={self.elbow.boundary_state()} "
            f"flex={self.wrist_flex.boundary_state()} "
            f"yaw={self.wrist_yaw.boundary_state()} "
            f"roll={self.wrist_roll.boundary_state()}"
        )


@dataclass
class SafeGripperController:
    """
    模拟量非线性夹爪控制器。

    正常运动时完整保留右夹爪的连续映射：
        mapped = trigger ** curve_gamma
        desired = open_pos + mapped * (close_pos - open_pos)

    检测到夹爪受阻后，不再继续追逐不可达的 desired：
    1. 向反方向回退 unload_backoff，快速释放位置误差；
    2. 进入 COMPLIANT 模式；
    3. Trigger 继续控制 hold_preload_min ~ hold_preload_max 的小预压力；
    4. Trigger 明显向反方向移动后，恢复完整范围的位置跟随。

    当前实测约定：夹爪数值减小表示闭合，增大表示张开。
    """

    key: str
    target: float

    open_pos: float
    close_pos: float
    hard_min: float
    hard_max: float

    close_step: float
    open_step: float
    curve_gamma: float

    # 使用一段时间内的真实位置范围判断是否仍在运动。
    motion_window: int = 6
    motion_epsilon: float = 0.15

    # 最终 Trigger 目标与实际位置至少相差多少，才允许判定受阻。
    block_error_threshold: float = 1.0

    # 受阻后向反方向回退，主动消除位置误差。
    unload_backoff: float = 1.0
    unload_frames: int = 4
    unload_tolerance: float = 0.20

    # COMPLIANT 模式中的最小和最大预压力位置量。
    hold_preload_min: float = 0.0
    hold_preload_max: float = 0.15

    # Trigger 请求离开接触点对应位置多少，才解除柔顺状态。
    release_deadband: float = 1.0

    mode: str = "TRACKING"

    # -1：闭合方向受阻；1：张开方向受阻；0：未受阻。
    blocked_direction: int = 0

    contact_position: Optional[float] = None
    contact_mapped_trigger: Optional[float] = None
    unload_target: Optional[float] = None
    compliant_anchor: Optional[float] = None

    unload_elapsed_frames: int = 0
    last_direction: int = 0

    actual_history: Deque[float] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.motion_window = max(3, int(self.motion_window))
        self.unload_frames = max(1, int(self.unload_frames))
        self.actual_history = deque(maxlen=self.motion_window)

    def mapped_trigger(self, trigger: float) -> float:
        """返回非线性映射后的 Trigger，范围仍为 [0, 1]。"""

        trigger = clamp(float(trigger), 0.0, 1.0)
        return trigger ** self.curve_gamma

    def desired_target(self, trigger: float) -> float:
        """将 Trigger 连续映射到完整夹爪工作范围。"""

        mapped = self.mapped_trigger(trigger)
        desired = (
            self.open_pos
            + mapped * (self.close_pos - self.open_pos)
        )
        return clamp(
            desired,
            self.hard_min,
            self.hard_max,
        )

    def _step_toward(self, desired: float) -> float:
        """使用独立开合步长平滑追踪目标。"""

        delta = float(desired) - self.target
        max_step = self.close_step if delta < 0.0 else self.open_step
        delta = clamp(delta, -max_step, max_step)
        return clamp(
            self.target + delta,
            self.hard_min,
            self.hard_max,
        )

    def _release_requested(self, desired: float) -> bool:
        """判断 Trigger 是否已经明显请求离开接触区域。"""

        if self.contact_position is None:
            return True

        if self.blocked_direction < 0:
            # 闭合受阻后，数值增大表示用户在请求张开。
            return (
                desired
                > self.contact_position + self.release_deadband
            )

        if self.blocked_direction > 0:
            # 张开受阻后，数值减小表示用户在请求闭合。
            return (
                desired
                < self.contact_position - self.release_deadband
            )

        return True

    def _compliant_preload(self, mapped: float) -> float:
        """
        根据接触后的 Trigger 增量计算小范围预压力。

        不是用 Trigger 重新控制完整位置范围，而是只控制
        hold_preload_min ~ hold_preload_max，避免重新建立大位置误差。
        """

        contact_mapped = self.contact_mapped_trigger
        if contact_mapped is None:
            return self.hold_preload_min

        if self.blocked_direction < 0:
            # 闭合受阻：接触后继续加深 Trigger 才增加预压力。
            denominator = max(1e-6, 1.0 - contact_mapped)
            ratio = (mapped - contact_mapped) / denominator
        else:
            # 张开受阻：接触后继续减小 Trigger 才增加反向预压力。
            denominator = max(1e-6, contact_mapped)
            ratio = (contact_mapped - mapped) / denominator

        ratio = clamp(ratio, 0.0, 1.0)
        return (
            self.hold_preload_min
            + ratio
            * (self.hold_preload_max - self.hold_preload_min)
        )

    def reset_compliance(self) -> None:
        """清除受阻状态，恢复普通模拟量位置跟随。"""

        self.mode = "TRACKING"
        self.blocked_direction = 0
        self.contact_position = None
        self.contact_mapped_trigger = None
        self.unload_target = None
        self.compliant_anchor = None
        self.unload_elapsed_frames = 0
        self.last_direction = 0
        self.actual_history.clear()

    def update(
        self,
        trigger: float,
        actual_position: float,
    ) -> Optional[str]:
        """
        根据 Trigger 和夹爪实际位置更新目标。

        返回事件：
        - BLOCKED_CLOSE / BLOCKED_OPEN：检测到受阻，开始卸力；
        - COMPLIANT_STARTED：卸力完成，进入柔顺控制；
        - COMPLIANT_RELEASED：Trigger 已离开接触区域；
        - None：状态未切换。
        """

        actual = clamp(
            float(actual_position),
            self.hard_min,
            self.hard_max,
        )
        mapped = self.mapped_trigger(trigger)
        desired = self.desired_target(trigger)
        released_event: Optional[str] = None

        # ====================================================
        # 1. 受阻后的主动卸力
        # ====================================================
        if self.mode == "UNLOADING":
            if self._release_requested(desired):
                self.reset_compliance()
                released_event = "COMPLIANT_RELEASED"
            else:
                if self.unload_target is None:
                    raise RuntimeError("UNLOADING 状态缺少 unload_target")

                self.target = self.unload_target
                self.unload_elapsed_frames += 1

                reached = (
                    abs(actual - self.unload_target)
                    <= self.unload_tolerance
                )
                timed_out = (
                    self.unload_elapsed_frames
                    >= self.unload_frames
                )

                if reached or timed_out:
                    # 以卸力后的真实位置作为柔顺基准，先消除位置误差。
                    self.compliant_anchor = actual
                    self.target = actual
                    self.mode = "COMPLIANT"
                    self.actual_history.clear()
                    return "COMPLIANT_STARTED"

                return None

        # ====================================================
        # 2. Trigger 控制的小范围柔顺夹持
        # ====================================================
        if self.mode == "COMPLIANT":
            if self._release_requested(desired):
                self.reset_compliance()
                released_event = "COMPLIANT_RELEASED"
            else:
                if self.compliant_anchor is None:
                    raise RuntimeError("COMPLIANT 状态缺少 compliant_anchor")

                preload = self._compliant_preload(mapped)

                if self.blocked_direction < 0:
                    # 闭合方向受阻：在基准位置上施加很小的闭合预压力。
                    compliant_target = self.compliant_anchor - preload
                else:
                    # 张开方向受阻：施加很小的张开预压力。
                    compliant_target = self.compliant_anchor + preload

                self.target = clamp(
                    compliant_target,
                    self.hard_min,
                    self.hard_max,
                )
                return None

        # ====================================================
        # 3. 普通 Trigger 非线性模拟量位置跟随
        # ====================================================
        candidate = self._step_toward(desired)

        if candidate < actual - 0.05:
            direction = -1  # 数值减小，闭合
        elif candidate > actual + 0.05:
            direction = 1   # 数值增大，张开
        else:
            direction = 0

        if direction == 0:
            self.last_direction = 0
            self.actual_history.clear()
        elif direction != self.last_direction:
            self.last_direction = direction
            self.actual_history.clear()
            self.actual_history.append(actual)
        else:
            self.actual_history.append(actual)

        enough_history = (
            len(self.actual_history)
            == self.actual_history.maxlen
        )

        actual_motion = 0.0
        if enough_history:
            actual_motion = (
                max(self.actual_history)
                - min(self.actual_history)
            )

        # desired_error 防止在正常到达目标后误报受阻；
        # candidate_error 防止步长太小、目标尚未真正领先时误报。
        desired_error = abs(actual - desired)
        candidate_error = abs(actual - candidate)

        blocked = (
            direction != 0
            and enough_history
            and actual_motion <= self.motion_epsilon
            and desired_error >= self.block_error_threshold
            and candidate_error >= min(
                0.20,
                self.block_error_threshold,
            )
        )

        if blocked:
            self.blocked_direction = direction
            self.contact_position = actual
            self.contact_mapped_trigger = mapped

            if direction < 0:
                # 闭合受阻：数值增大，向张开方向回退。
                self.unload_target = clamp(
                    actual + self.unload_backoff,
                    self.hard_min,
                    self.hard_max,
                )
                event = "BLOCKED_CLOSE"
            else:
                # 张开受阻：数值减小，向闭合方向回退。
                self.unload_target = clamp(
                    actual - self.unload_backoff,
                    self.hard_min,
                    self.hard_max,
                )
                event = "BLOCKED_OPEN"

            self.target = self.unload_target
            self.mode = "UNLOADING"
            self.unload_elapsed_frames = 0
            self.actual_history.clear()
            return event

        self.target = candidate
        return released_event

    def capture_hold_target(
        self,
        observation: Dict[str, Any],
    ) -> None:
        """冻结瞬间将夹爪目标同步到真实位置并退出柔顺状态。"""

        if self.key not in observation:
            raise RuntimeError(
                "夹爪冻结失败，observation 缺少："
                f"{self.key}"
            )

        self.target = clamp(
            float(observation[self.key]),
            self.hard_min,
            self.hard_max,
        )
        self.reset_compliance()

    def debug(self) -> str:
        return (
            f"key={self.key}, "
            f"target={self.target:.3f}, "
            f"mode={self.mode}, "
            f"blocked_direction={self.blocked_direction}, "
            f"working=[{self.close_pos:.3f},{self.open_pos:.3f}], "
            f"hard=[{self.hard_min:.3f},{self.hard_max:.3f}]"
        )


# ============================================================
# 参数与初始化
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quest UDP -> AlohaMini 单臂安全控制桥接脚本"
    )

    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5005)
    parser.add_argument("--udp-timeout", type=float, default=0.5)
    parser.add_argument("--estop-file", default="/tmp/alohamini_estop")
    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")

    parser.add_argument("--hand", choices=["right", "left"], default="right")
    parser.add_argument("--enable-key", default=None)
    parser.add_argument("--enable-threshold", type=float, default=0.5)

    parser.add_argument("--pan-key", default=None)
    parser.add_argument("--lift-key", default=None)
    parser.add_argument("--elbow-key", default=None)
    parser.add_argument("--wrist-flex-key", default=None)
    parser.add_argument("--wrist-yaw-key", default=None)
    parser.add_argument("--wrist-roll-key", default=None)

    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--pos-scale", type=float, default=80.0)
    parser.add_argument("--rot-scale", type=float, default=120.0)

    parser.add_argument("--max-step-arm", type=float, default=4.0)
    parser.add_argument("--max-step-wrist", type=float, default=3.0)
    parser.add_argument("--max-step-wrist-roll", type=float, default=1.0)

    parser.add_argument("--safe-pan", type=float, default=60.0)
    parser.add_argument("--safe-lift", type=float, default=45.0)
    parser.add_argument("--safe-elbow", type=float, default=45.0)
    parser.add_argument("--safe-wrist-flex", type=float, default=60.0)
    parser.add_argument("--safe-wrist-yaw", type=float, default=60.0)
    parser.add_argument("--safe-wrist-roll", type=float, default=20.0)
    parser.add_argument(
        "--warning-scale",
        type=float,
        default=0.5,
        help="接近软件边界减速区的整体缩放倍率",
    )

    parser.add_argument("--sign-pan", type=float, default=1.0)
    parser.add_argument("--sign-lift", type=float, default=1.0)
    parser.add_argument("--sign-elbow", type=float, default=1.0)
    parser.add_argument("--sign-wrist-flex", type=float, default=1.0)
    parser.add_argument("--sign-wrist-yaw", type=float, default=1.0)
    parser.add_argument("--sign-wrist-roll", type=float, default=1.0)

    axis_choices = ["roll", "pitch", "yaw"]
    parser.add_argument(
        "--wrist-flex-axis",
        choices=axis_choices,
        default="roll",
    )
    parser.add_argument(
        "--wrist-yaw-axis",
        choices=axis_choices,
        default="yaw",
    )
    parser.add_argument(
        "--wrist-roll-axis",
        choices=axis_choices,
        default="pitch",
    )

    parser.add_argument("--enable-gripper", action="store_true")
    parser.add_argument("--gripper-key", default=None)
    parser.add_argument("--gripper-trigger-key", default=None)
    parser.add_argument("--gripper-open-pos", type=float, default=60.0)
    parser.add_argument("--gripper-close-pos", type=float, default=-16.0)
    parser.add_argument("--gripper-hard-min", type=float, default=-18.0)
    parser.add_argument("--gripper-hard-max", type=float, default=62.0)
    parser.add_argument("--gripper-close-step", type=float, default=3.0)
    parser.add_argument("--gripper-open-step", type=float, default=3.5)
    parser.add_argument("--gripper-curve-gamma", type=float, default=0.4)
    parser.add_argument(
        "--gripper-motion-window",
        type=int,
        default=6,
        help="受阻检测使用的实际位置观察窗口",
    )
    parser.add_argument(
        "--gripper-motion-epsilon",
        type=float,
        default=0.15,
        help="窗口内位置变化不超过该值时视为几乎停止",
    )
    parser.add_argument(
        "--gripper-block-error",
        type=float,
        default=1.0,
        help="Trigger 最终目标与实际位置误差达到该值才判定受阻",
    )
    parser.add_argument(
        "--gripper-unload-backoff",
        type=float,
        default=1.0,
        help="检测到受阻后向反方向回退的距离",
    )
    parser.add_argument(
        "--gripper-unload-frames",
        type=int,
        default=4,
        help="主动卸力阶段最多保持的控制周期数",
    )
    parser.add_argument(
        "--gripper-unload-tolerance",
        type=float,
        default=0.20,
        help="实际位置接近卸力目标的允许误差",
    )
    parser.add_argument(
        "--gripper-hold-preload-min",
        type=float,
        default=0.0,
        help="柔顺夹持的最小预压力位置量",
    )
    parser.add_argument(
        "--gripper-hold-preload-max",
        type=float,
        default=0.15,
        help="Trigger 完全加深时允许的最大预压力位置量",
    )
    parser.add_argument(
        "--gripper-release-deadband",
        type=float,
        default=1.0,
        help="Trigger 目标离开接触位置多少后恢复完整位置控制",
    )

    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-keys", action="store_true")
    parser.add_argument("--reset-on-start", action="store_true", help="启动 Quest 控制前，缓慢复位当前 hand 对应的机械臂",)
    parser.add_argument(
    "--reset-duration",
    type=float,
    default=8.0,
    help="机械臂复位到初始位所需时间，单位为秒",
    )
    parser.add_argument(
        "--startup-release-seconds",
        type=float,
        default=0.3,
        help="启动后 Grip 必须连续松开的时间",
    )
    parser.add_argument(
        "--status-log-interval",
        type=float,
        default=0.25,
        help="正常状态日志间隔，0 表示每个控制周期打印",
    )
    parser.add_argument(
        "--limit-log-interval",
        type=float,
        default=1.0,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive_names = (
        "fps",
        "udp_timeout",
        "max_step_arm",
        "max_step_wrist",
        "max_step_wrist_roll",
        "safe_pan",
        "safe_lift",
        "safe_elbow",
        "safe_wrist_flex",
        "safe_wrist_yaw",
        "safe_wrist_roll",
    )

    for name in positive_names:
        if float(getattr(args, name)) <= 0.0:
            raise ValueError(
                f"--{name.replace('_', '-')} 必须大于 0"
            )

    if not 0.0 <= args.enable_threshold <= 1.0:
        raise ValueError(
            "--enable-threshold 必须位于 [0, 1]"
        )

    if args.warning_scale < 0.0:
        raise ValueError(
            "--warning-scale 不能小于 0"
        )

    if not args.enable_gripper:
        return

    if args.gripper_hard_min >= args.gripper_hard_max:
        raise ValueError(
            "夹爪 hard_min 必须小于 hard_max"
        )

    if not (
        args.gripper_hard_min
        <= args.gripper_close_pos
        < args.gripper_open_pos
        <= args.gripper_hard_max
    ):
        raise ValueError(
            "夹爪范围必须满足："
            "hard_min <= close_pos < open_pos <= hard_max"
        )

    if args.gripper_curve_gamma <= 0.0:
        raise ValueError(
            "--gripper-curve-gamma 必须大于 0"
        )

    if (
        args.gripper_close_step <= 0.0
        or args.gripper_open_step <= 0.0
    ):
        raise ValueError(
            "夹爪开合步长必须大于 0"
        )

    if args.gripper_motion_window < 3:
        raise ValueError(
            "--gripper-motion-window 必须至少为 3"
        )
    if args.gripper_motion_epsilon < 0.0:
        raise ValueError(
            "--gripper-motion-epsilon 不能小于 0"
        )
    if args.gripper_block_error <= 0.0:
        raise ValueError(
            "--gripper-block-error 必须大于 0"
        )
    if args.gripper_unload_backoff < 0.0:
        raise ValueError(
            "--gripper-unload-backoff 不能小于 0"
        )
    if args.gripper_unload_frames <= 0:
        raise ValueError(
            "--gripper-unload-frames 必须大于 0"
        )
    if args.gripper_unload_tolerance < 0.0:
        raise ValueError(
            "--gripper-unload-tolerance 不能小于 0"
        )
    if args.gripper_hold_preload_min < 0.0:
        raise ValueError(
            "--gripper-hold-preload-min 不能小于 0"
        )
    if (
        args.gripper_hold_preload_max
        < args.gripper_hold_preload_min
    ):
        raise ValueError(
            "夹爪最大预压力不能小于最小预压力"
        )
    if args.gripper_release_deadband < 0.0:
        raise ValueError(
            "--gripper-release-deadband 不能小于 0"
        )


def run_initial_pose_reset(
    args: argparse.Namespace,
) -> bool:
    if not args.reset_on_start:
        return False

    if args.dry_run:
        print(
            "[RESET] safe_bridge 处于 dry-run，"
            "跳过真机初始位复位"
        )
        return False

    script_name = {
        "right": "right_arm_initial_pose.py",
        "left": "left_arm_initial_pose.py",
    }[args.hand]

    side_name = {
        "right": "右",
        "left": "左",
    }[args.hand]

    reset_script = Path(__file__).with_name(
        script_name
    )

    if not reset_script.exists():
        raise FileNotFoundError(
            f"找不到{side_name}臂初始位复位脚本："
            f"{reset_script}"
        )

    print()
    print("=" * 60)
    print(
        f"[RESET] 即将把{side_name}机械臂"
        "缓慢移动到预设初始位"
    )
    print("[RESET] 请确认机械臂周围没有障碍物")
    print(
        f"[RESET] 请松开 Quest "
        f"{side_name}手柄 Grip"
    )
    print("[RESET] 请确保有人能够随时断电")
    print("=" * 60)

    confirm = input(
        "确认开始复位？输入 y 后回车："
    ).strip().lower()

    if confirm not in {"y", "yes"}:
        print("[RESET] 用户取消复位，程序退出")
        raise SystemExit(0)

    command = [
        sys.executable,
        str(reset_script),
        "--reset",
        "--duration",
        str(args.reset_duration),
        "--fps",
        str(args.fps),
    ]

    # 新建的左臂脚本支持连接参数与跳过二次确认。
    if args.hand == "left":
        command.extend(
            [
                "--remote-ip",
                str(args.remote_ip),
                "--robot-model",
                str(args.robot_model),
                "--yes",
            ]
        )

    print(
        f"[RESET] 执行命令："
        f"{' '.join(command)}"
    )

    try:
        subprocess.run(
            command,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"{side_name}臂初始位复位失败，"
            f"退出码：{exc.returncode}"
        ) from exc

    # 等待复位脚本释放与 Host 的连接。
    time.sleep(0.5)

    print(
        f"[RESET] {side_name}臂初始位复位完成"
    )
    print(
        "[RESET] 后续必须先松开 Grip，"
        "再次按下后才能使能控制"
    )

    return True

def get_observation_or_fail(robot: LeKiwiClient) -> Dict[str, Any]:
    try:
        return robot.get_observation()
    except Exception as exc:
        print(
            "[SAFETY][HOST_FAULT] "
            f"读取机器人状态失败：{type(exc).__name__}: {exc}"
        )
        raise SystemExit(1) from exc


def send_action_or_fail(
    robot: LeKiwiClient,
    action: Dict[str, float],
) -> None:
    try:
        robot.send_action(action)
    except RecursionError:
        raise
    except Exception as exc:
        print(
            "[SAFETY][HOST_FAULT] "
            f"发送动作失败：{type(exc).__name__}: {exc}"
        )
        raise SystemExit(1) from exc


def validate_unique_keys(
    args: argparse.Namespace,
    include_gripper: bool,
) -> None:
    keys = [
        args.pan_key,
        args.lift_key,
        args.elbow_key,
        args.wrist_flex_key,
        args.wrist_yaw_key,
        args.wrist_roll_key,
    ]
    if include_gripper:
        keys.append(args.gripper_key)

    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise RuntimeError(f"控制键存在重复映射：{duplicates}")


def validate_robot_keys(
    robot: LeKiwiClient,
    observation: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    required = [
        args.pan_key,
        args.lift_key,
        args.elbow_key,
        args.wrist_flex_key,
        args.wrist_yaw_key,
        args.wrist_roll_key,
    ]
    if args.enable_gripper:
        required.append(args.gripper_key)

    for key in required:
        if key not in robot.action_features:
            raise RuntimeError(f"action_features 中不存在：{key}")
        if key not in observation:
            raise RuntimeError(f"observation 中不存在：{key}")


def make_joint(
    *,
    observation: Optional[Dict[str, Any]],
    name: str,
    key: str,
    safe_range: float,
    max_step: float,
    warning_margin: float,
) -> JointTarget:
    current = 0.0
    if observation is not None:
        if key not in observation:
            raise RuntimeError(f"observation 中不存在关节：{key}")
        current = float(observation[key])

    return JointTarget(
        name=name,
        key=key,
        target=current,
        min_value=current - float(safe_range),
        max_value=current + float(safe_range),
        max_step=float(max_step),
        warning_margin=max(0.0, float(warning_margin)),
    )


def build_controllers(
    args: argparse.Namespace,
    observation: Optional[Dict[str, Any]],
) -> Tuple[FullArmController, Optional[SafeGripperController]]:
    """
    独立初始化机械臂与夹爪。

    重要：夹爪是否启用不得影响六个机械臂关节的初始化。
    旧代码把 “未启用夹爪” 的 else 错误地用于重建六个零目标关节，
    会导致启动后机械臂立即向 0 跳动；此处彻底拆开。
    """
    warning = args.warning_scale

    pan = make_joint(
        observation=observation,
        name="pan",
        key=args.pan_key,
        safe_range=args.safe_pan,
        max_step=args.max_step_arm,
        warning_margin=8.0 * warning,
    )
    lift = make_joint(
        observation=observation,
        name="lift",
        key=args.lift_key,
        safe_range=args.safe_lift,
        max_step=args.max_step_arm,
        warning_margin=6.0 * warning,
    )
    elbow = make_joint(
        observation=observation,
        name="elbow",
        key=args.elbow_key,
        safe_range=args.safe_elbow,
        max_step=args.max_step_arm,
        warning_margin=6.0 * warning,
    )
    wrist_flex = make_joint(
        observation=observation,
        name="wrist_flex",
        key=args.wrist_flex_key,
        safe_range=args.safe_wrist_flex,
        max_step=args.max_step_wrist,
        warning_margin=4.0 * warning,
    )
    wrist_yaw = make_joint(
        observation=observation,
        name="wrist_yaw",
        key=args.wrist_yaw_key,
        safe_range=args.safe_wrist_yaw,
        max_step=args.max_step_wrist,
        warning_margin=4.0 * warning,
    )
    wrist_roll = make_joint(
        observation=observation,
        name="wrist_roll",
        key=args.wrist_roll_key,
        safe_range=args.safe_wrist_roll,
        max_step=args.max_step_wrist_roll,
        warning_margin=2.0 * warning,
    )

    arm_controller = FullArmController(
        pan=pan,
        lift=lift,
        elbow=elbow,
        wrist_flex=wrist_flex,
        wrist_yaw=wrist_yaw,
        wrist_roll=wrist_roll,
        pos_scale=args.pos_scale,
        rot_scale=args.rot_scale,
        sign_pan=args.sign_pan,
        sign_lift=args.sign_lift,
        sign_elbow=args.sign_elbow,
        sign_wrist_flex=args.sign_wrist_flex,
        sign_wrist_yaw=args.sign_wrist_yaw,
        sign_wrist_roll=args.sign_wrist_roll,
        wrist_flex_axis=args.wrist_flex_axis,
        wrist_yaw_axis=args.wrist_yaw_axis,
        wrist_roll_axis=args.wrist_roll_axis,
    )

    gripper_controller: Optional[SafeGripperController] = None
    if args.enable_gripper:
        if observation is None:
            initial_gripper = args.gripper_open_pos
        else:
            if args.gripper_key not in observation:
                raise RuntimeError(
                    f"observation 中不存在夹爪：{args.gripper_key}"
                )
            initial_gripper = float(observation[args.gripper_key])

        gripper_controller = SafeGripperController(
            key=args.gripper_key,
            target=clamp(
                initial_gripper,
                args.gripper_hard_min,
                args.gripper_hard_max,
            ),
            open_pos=args.gripper_open_pos,
            close_pos=args.gripper_close_pos,
            hard_min=args.gripper_hard_min,
            hard_max=args.gripper_hard_max,
            close_step=args.gripper_close_step,
            open_step=args.gripper_open_step,
            curve_gamma=args.gripper_curve_gamma,
            motion_window=args.gripper_motion_window,
            motion_epsilon=args.gripper_motion_epsilon,
            block_error_threshold=args.gripper_block_error,
            unload_backoff=args.gripper_unload_backoff,
            unload_frames=args.gripper_unload_frames,
            unload_tolerance=args.gripper_unload_tolerance,
            hold_preload_min=args.gripper_hold_preload_min,
            hold_preload_max=args.gripper_hold_preload_max,
            release_deadband=args.gripper_release_deadband,
        )

    return arm_controller, gripper_controller


def print_controller_init(
    controller: FullArmController,
    gripper: Optional[SafeGripperController],
) -> None:
    print("[INIT] 关节初始目标与相对安全范围：")
    for joint in controller.joints:
        print(
            f"  {joint.name:>12s}: key={joint.key}, "
            f"target={joint.target:.3f}, "
            f"range=[{joint.min_value:.3f}, {joint.max_value:.3f}], "
            f"max_step={joint.max_step:.3f}"
        )

    if gripper is not None:
        print(
            "[INIT][GRIPPER] "
            f"key={gripper.key}, target={gripper.target:.3f}, "
            f"open={gripper.open_pos:.3f}, close={gripper.close_pos:.3f}, "
            f"hard=[{gripper.hard_min:.3f}, {gripper.hard_max:.3f}], "
            f"gamma={gripper.curve_gamma:.3f}, "
            f"block_window={gripper.motion_window}, "
            f"unload={gripper.unload_backoff:.3f}, "
            f"preload=[{gripper.hold_preload_min:.3f},"
            f"{gripper.hold_preload_max:.3f}]"
        )


# ============================================================
# 固定目标与动作发送
# ============================================================

def capture_hold_targets(
    observation: Dict[str, Any],
    controller: FullArmController,
    gripper: Optional[SafeGripperController],
) -> None:
    """只在进入冻结状态的瞬间调用一次。"""
    controller.capture_hold_targets(observation)
    if gripper is not None:
        gripper.capture_hold_target(observation)


def check_startup_targets(
    observation: Dict[str, Any],
    controller: FullArmController,
    tolerance: float = 0.5,
) -> None:
    print("=" * 68)
    print("[STARTUP_CHECK] 检查启动目标")
    errors: list[str] = []

    for key, target in controller.targets().items():
        if key not in observation:
            errors.append(f"observation 中不存在：{key}")
            continue

        actual = float(observation[key])
        difference = float(target) - actual
        print(
            f"[STARTUP_CHECK] {key}: "
            f"actual={actual:.3f}, target={target:.3f}, "
            f"diff={difference:+.3f}"
        )
        if abs(difference) > tolerance:
            errors.append(f"{key} 目标偏差过大：{difference:+.3f}")

    print("=" * 68)

    if errors:
        raise RuntimeError("启动安全检查失败：\n" + "\n".join(errors))


def build_controller_action(
    controller: FullArmController,
    gripper: Optional[SafeGripperController],
) -> Dict[str, float]:
    """
    构造最小动作包。

    只发送：
    1. 当前控制侧真正启用的关节；
    2. 当前启用的夹爪；
    3. 为零的底盘速度。

    不再把另一只机械臂和升降轴 observation
    原样复制回 Host。
    """

    action: Dict[str, float] = {
        "x.vel": 0.0,
        "y.vel": 0.0,
        "theta.vel": 0.0,
    }

    action.update(
        controller.active_targets()
    )

    if gripper is not None:
        action[gripper.key] = float(
            gripper.target
        )

    return action


def send_controller_targets(
    robot: LeKiwiClient,
    controller: FullArmController,
    gripper: Optional[SafeGripperController],
    state: RuntimeState,
    *,
    force: bool = False,
    change_epsilon: float = 1e-3,
) -> bool:
    """
    只在目标真正变化时发送动作。

    force=True 用于：
    - Grip 释放瞬间；
    - UDP 超时瞬间；
    - 软件急停瞬间。

    返回：
    - True：实际发送了动作；
    - False：目标未变化，没有发送。
    """

    action = build_controller_action(
        controller,
        gripper,
    )

    positions = {
        key: float(value)
        for key, value in action.items()
        if key.endswith(".pos")
    }

    # 没有任何受控位置键时，不必发送底盘零速度。
    if not positions:
        return False

    changed = False

    if (
        positions.keys()
        != state.last_sent_positions.keys()
    ):
        changed = True
    else:
        for key, value in positions.items():
            previous = state.last_sent_positions[
                key
            ]

            if (
                abs(value - previous)
                > change_epsilon
            ):
                changed = True
                break

    if not force and not changed:
        return False

    send_action_or_fail(
        robot,
        action,
    )

    state.last_sent_positions = dict(
        positions
    )

    return True


# ============================================================
# UDP 样本与运行状态
# ============================================================

@dataclass(frozen=True)
class QuestSample:
    position: Vec3
    euler: Vec3
    enable_value: float
    raw_enabled: bool
    trigger: float


def parse_quest_sample(
    payload: Dict[str, Any],
    side: ArmSideConfig,
    args: argparse.Namespace,
) -> QuestSample:
    position = (
        get_float(payload, side.x_key, 0.0),
        get_float(payload, side.y_key, 0.0),
        get_float(payload, side.z_key, 0.0),
    )

    euler = quat_to_euler(
        get_float(payload, side.qx_key, 0.0),
        get_float(payload, side.qy_key, 0.0),
        get_float(payload, side.qz_key, 0.0),
        get_float(payload, side.qw_key, 1.0),
    )

    enable_value = get_float(payload, side.enable_key, 0.0)
    raw_enabled = enable_value >= args.enable_threshold
    trigger = clamp(get_float(payload, side.trigger_key, 0.0), 0.0, 1.0)

    return QuestSample(
        position=position,
        euler=euler,
        enable_value=enable_value,
        raw_enabled=raw_enabled,
        trigger=trigger,
    )


@dataclass
class RuntimeState:
    previous_enabled: bool = False

    timeout_latched: bool = False
    timeout_reported: bool = False
    timeout_wait_reported: bool = False

    startup_locked: bool = True
    startup_wait_reported: bool = False
    startup_release_frames: int = 0

    estop_latched: bool = False
    estop_reported: bool = False

    last_send_time: float = 0.0
    last_limit_log_time: float = 0.0
    last_status_log_time: float = 0.0

     # 保存上一次实际发送的位置目标，
    # 防止静止时重复写入完全相同的 Goal_Position。
    last_sent_positions: Dict[str, float] = field(
        default_factory=dict
    )


def should_log(now: float, previous: float, interval: float) -> bool:
    return interval <= 0.0 or now - previous >= interval


# ============================================================
# 主程序
# ============================================================

def main() -> None:
    args = parse_args()
    validate_args(args)


    side = make_arm_side_config(args)
    apply_side_config_to_args(args, side)
    validate_unique_keys(args, args.enable_gripper)
    print_side_config(side)

    run_initial_pose_reset(args)


    period = 1.0 / args.fps
    # 不把 socket timeout 直接设成 UDP 安全阈值，否则急停文件最多延迟 0.5 秒才被检查。
    socket_poll_timeout = min(0.05, max(0.01, args.udp_timeout / 5.0))

    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_socket.bind((args.listen_host, args.listen_port))
    udp_socket.settimeout(socket_poll_timeout)

    print(f"[UDP] Listening on {args.listen_host}:{args.listen_port}")
    print(
        f"[CTRL] hand={args.hand}, fps={args.fps}, "
        f"enable={side.enable_key}, threshold={args.enable_threshold}"
    )

    robot: Optional[LeKiwiClient] = None
    initial_observation: Optional[Dict[str, Any]] = None

    try:
        if not args.dry_run:
            robot = LeKiwiClient(
                make_robot_config(args.remote_ip, args.robot_model)
            )
            print("[ROBOT] Connecting to LeKiwi host...")
            robot.connect()
            print("[ROBOT] Connected.")

            initial_observation = get_observation_or_fail(robot)

            if args.print_keys:
                print("\n=== ACTION FEATURES ===")
                for key in robot.action_features.keys():
                    print(key)
                print("\n=== OBSERVATION KEYS ===")
                for key, value in initial_observation.items():
                    print(key, "=", value)
                print("=" * 68)

            validate_robot_keys(robot, initial_observation, args)

        controller, gripper = build_controllers(
            args,
            initial_observation,
        )
        print_controller_init(controller, gripper)

        state = RuntimeState()
        startup_release_required = max(
            3,
            int(args.fps * args.startup_release_seconds),
        )
        estop_path = Path(args.estop_file)

        latest_payload: Optional[Dict[str, Any]] = None
        latest_addr: Optional[Tuple[str, int]] = None
        last_packet_time: Optional[float] = None

        if not args.dry_run:
            assert robot is not None
            assert initial_observation is not None

            capture_hold_targets(
                initial_observation,
                controller,
                gripper,
            )
            check_startup_targets(
                initial_observation,
                controller,
                tolerance=0.5,
            )
          
            print(
                "[SAFETY][STARTUP_HOLD] 已捕获当前实际位置；"
                "请先松开 Grip，再次按下后才能控制"
            )

        while True:
            # ------------------------------------------------------------
            # 1. 接收 UDP；异常包不覆盖上一份有效数据。
            # ------------------------------------------------------------
            try:
                packet, address = udp_socket.recvfrom(65535)
                decoded = json.loads(packet.decode("utf-8"))
                if isinstance(decoded, dict):
                    latest_payload = decoded
                    latest_addr = address
                    last_packet_time = time.monotonic()
                else:
                    print("[UDP][WARN] payload 必须是 JSON object")
            except socket.timeout:
                pass
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                print(f"[UDP][WARN] 无效数据：{exc}")
            except Exception as exc:
                print(f"[UDP][WARN] {type(exc).__name__}: {exc}")

            now = time.monotonic()
            if now - state.last_send_time < period:
                continue
            state.last_send_time = now

            observation: Optional[Dict[str, Any]] = None
            if not args.dry_run:
                assert robot is not None
                observation = get_observation_or_fail(robot)

            # ------------------------------------------------------------
            # 2. 最高优先级：软件急停，仅在触发瞬间捕获一次。
            # ------------------------------------------------------------
            if estop_path.exists() and not state.estop_latched:
                if observation is not None:
                    capture_hold_targets(
                        observation,
                        controller,
                        gripper,
                    )
                state.estop_latched = True

            if state.estop_latched:
                if not state.estop_reported:
                    print(
                        "[SAFETY][ESTOP] 软件急停已触发并锁存；"
                        "必须重启程序才能恢复"
                    )
                    state.estop_reported = True

                controller.reset_hand_reference()
                if not args.dry_run:
                    assert robot is not None
                    assert observation is not None
                  

                state.previous_enabled = False
                continue

            # ------------------------------------------------------------
            # 3. 尚未收到 Quest 数据：保持启动快照。
            # ------------------------------------------------------------
            if (
                latest_payload is None
                or last_packet_time is None
            ):
                # 还没有控制输入时，不向电机重复写入目标。
                continue

            # ------------------------------------------------------------
            # 4. UDP 超时：刚进入时捕获一次，之后只发送固定目标。
            # ------------------------------------------------------------
            packet_age = now - last_packet_time
            udp_timed_out = packet_age > args.udp_timeout

            if udp_timed_out:
                if not state.timeout_latched:
                    if observation is not None:
                        capture_hold_targets(
                            observation,
                            controller,
                            gripper,
                        )

                    state.timeout_latched = True
                    state.timeout_wait_reported = False

                    if not args.dry_run:
                        assert robot is not None

                        send_controller_targets(
                            robot,
                            controller,
                            gripper,
                            state,
                            force=True,
                        )

                if not state.timeout_reported:
                    print(
                        "[SAFETY][UDP_TIMEOUT] "
                        f"{packet_age:.3f}s 未收到 Quest 数据，"
                        "已发送一次当前位置保持目标"
                    )
                    state.timeout_reported = True

                controller.reset_hand_reference()
                state.previous_enabled = False
                continue

            state.timeout_reported = False
            sample = parse_quest_sample(latest_payload, side, args)

            # ------------------------------------------------------------
            # 5. UDP 恢复后必须先松开 Grip。
            # ------------------------------------------------------------
            if state.timeout_latched:
                controller.reset_hand_reference()

                if sample.raw_enabled:
                    if not state.timeout_wait_reported:
                        print(
                            "[SAFETY][WAIT_RELEASE] UDP 已恢复，"
                            "但 Grip 仍按下；请先松开"
                        )
                        state.timeout_wait_reported = True
                else:
                    state.timeout_latched = False
                    state.timeout_wait_reported = False
                    print(
                        "[SAFETY][REARMED] 已检测到 Grip 松开；"
                        "再次按下后恢复控制"
                    )

                if not args.dry_run:
                    assert robot is not None
                    assert observation is not None
                    

                state.previous_enabled = False
                continue

            # ------------------------------------------------------------
            # 6. 启动锁：连续松开约 0.3 秒后才解除。
            # ------------------------------------------------------------
            if state.startup_locked:
                controller.reset_hand_reference()

                if sample.raw_enabled:
                    state.startup_release_frames = 0
                    if not state.startup_wait_reported:
                        print(
                            "[SAFETY][WAIT_RELEASE_ON_START] "
                            "Grip 当前处于按下状态，请先完全松开"
                        )
                        state.startup_wait_reported = True
                else:
                    state.startup_release_frames += 1
                    if (
                        state.startup_release_frames
                        >= startup_release_required
                    ):
                        state.startup_locked = False
                        state.startup_wait_reported = False
                        state.startup_release_frames = 0
                        print(
                            "[SAFETY][STARTUP_REARMED] "
                            "已稳定检测到 Grip 松开；再次按下后开始控制"
                        )

                if not args.dry_run:
                    assert robot is not None
                    assert observation is not None
                    

                state.previous_enabled = False
                continue

            enabled = sample.raw_enabled

            # ------------------------------------------------------------
            # 7. dry-run：仅验证手柄、状态机和限位逻辑。
            # ------------------------------------------------------------
            if args.dry_run:
                controller.update(
                    sample.position,
                    sample.euler,
                    enabled,
                )
                if enabled and gripper is not None:
                    gripper.update(
                        sample.trigger,
                        gripper.target,
                    )

                if should_log(
                    now,
                    state.last_limit_log_time,
                    args.limit_log_interval,
                ):
                    controller.print_limit_state()
                    state.last_limit_log_time = now

                if should_log(
                    now,
                    state.last_status_log_time,
                    args.status_log_interval,
                ):
                    print(
                        f"[DRY] from={latest_addr} enabled={enabled} "
                        f"grip={sample.enable_value:.3f} "
                        f"pos={sample.position} euler={sample.euler} "
                        f"{controller.debug()}"
                    )
                    state.last_status_log_time = now

                state.previous_enabled = enabled
                continue

            # ------------------------------------------------------------
            # 8. 真机正常控制。
            # ------------------------------------------------------------
            assert robot is not None
            assert observation is not None

            grip_released = state.previous_enabled and not enabled
            if grip_released:
                capture_hold_targets(
                    observation,
                    controller,
                    gripper,
                )

                send_controller_targets(
                    robot,
                    controller,
                    gripper,
                    state,
                    force=True,
                )

                print(
                    "[SAFETY][GRIP_RELEASED] "
                    "已捕获实际位置并发送一次保持目标"
                )

            if enabled:
                controller.update(
                    sample.position,
                    sample.euler,
                    True,
                )

                if gripper is not None:
                    actual_gripper_position = float(
                        observation[gripper.key]
                    )

                    gripper_event = gripper.update(
                        sample.trigger,
                        actual_gripper_position,
                    )

                    # 原有事件日志保留。

                send_controller_targets(
                    robot,
                    controller,
                    gripper,
                    state,
                    force=False,
                )

            else:
                controller.reset_hand_reference()

            

            if should_log(
                now,
                state.last_limit_log_time,
                args.limit_log_interval,
            ):
                controller.print_limit_state()
                state.last_limit_log_time = now

            if should_log(
                now,
                state.last_status_log_time,
                args.status_log_interval,
            ):
                gripper_text = ""
                if gripper is not None:
                    actual_gripper = float(
                        observation.get(
                            gripper.key,
                            gripper.target,
                        )
                    )
                    target_error = (
                        gripper.target
                        - actual_gripper
                    )

                    gripper_text = (
                        f", trigger={sample.trigger:.3f}"
                        f", mapped_trigger="
                        f"{gripper.mapped_trigger(sample.trigger):.3f}"
                        f", gripper_desired="
                        f"{gripper.desired_target(sample.trigger):.3f}"
                        f", gripper_actual={actual_gripper:.3f}"
                        f", gripper_target={gripper.target:.3f}"
                        f", gripper_error={target_error:+.3f}"
                        f", gripper_mode={gripper.mode}"
                    )

                print(
                    f"[SEND] from={latest_addr} enabled={enabled} "
                    f"grip={sample.enable_value:.3f} "
                    f"timeout_latched={state.timeout_latched} "
                    f"estop={state.estop_latched} "
                    f"pos={sample.position} euler={sample.euler} "
                    f"{controller.debug()}{gripper_text}"
                )
                state.last_status_log_time = now

            state.previous_enabled = enabled

    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt")
    finally:
        try:
            udp_socket.close()
        except Exception:
            pass

        if robot is not None:
            try:

                if robot.is_connected:
                    robot.disconnect()
                    print("[ROBOT] Disconnected.")
            except Exception:
                pass


if __name__ == "__main__":
    main()