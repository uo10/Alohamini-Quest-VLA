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
import json
import math
import socket
import time
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def get_float(payload: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(payload.get(key, default))
        if not math.isfinite(value):
            return default
        return value
    except Exception:
        return default


def make_robot_config(remote_ip: str, robot_model: str):
    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="quest_arm_full_bridge",
            robot_model=robot_model,
        )
    except TypeError:
        return LeKiwiClientConfig(remote_ip=remote_ip, id="quest_arm_full_bridge")


def build_safe_action_from_observation(robot, obs: Dict[str, Any]) -> Dict[str, float]:
    action: Dict[str, float] = {}
    missing = []

    for key in robot.action_features.keys():
        if key not in obs:
            missing.append(key)
        else:
            action[key] = float(obs[key])

    if missing:
        raise RuntimeError(
            "Action/observation keys mismatch. Refuse to fill missing keys with 0.0. "
            f"Missing keys: {missing}"
        )

    for key in ("x.vel", "y.vel", "theta.vel"):
        if key in action:
            action[key] = 0.0

    return action


def quat_to_euler(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    # roll
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    # yaw
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def angle_delta(cur: float, last: float) -> float:
    d = cur - last
    while d > math.pi:
        d -= 2.0 * math.pi
    while d < -math.pi:
        d += 2.0 * math.pi
    return d


def select_axis_delta(axis: str, d_roll: float, d_pitch: float, d_yaw: float) -> float:
    axis = axis.lower()
    if axis == "roll":
        return d_roll
    if axis == "pitch":
        return d_pitch
    if axis == "yaw":
        return d_yaw
    raise ValueError(f"Invalid axis: {axis}. Use roll/pitch/yaw.")


@dataclass
class JointTarget:
    name: str
    key: str
    target: float
    min_value: float
    max_value: float
    max_step: float
    warning_margin: float = 0.0

    def apply_delta(self, delta: float) -> None:
        delta = clamp(float(delta), -self.max_step, self.max_step)

        # 正向运动时，检查与上限的距离
        if delta > 0:
            distance = self.max_value - self.target

            # 已到或越过上限：禁止继续向上限运动
            if distance <= 0:
                delta = 0.0

            # 接近上限：按距离逐渐降低速度
            elif self.warning_margin > 0 and distance < self.warning_margin:
                scale = max(0.15, distance / self.warning_margin)
                delta *= scale

        # 负向运动时，检查与下限的距离
        elif delta < 0:
            distance = self.target - self.min_value

            # 已到或越过下限：禁止继续向下限运动
            if distance <= 0:
                delta = 0.0

            # 接近下限：按距离逐渐降低速度
            elif self.warning_margin > 0 and distance < self.warning_margin:
                scale = max(0.15, distance / self.warning_margin)
                delta *= scale

        self.target = clamp(
            self.target + delta,
            self.min_value,
            self.max_value,
        )
    def boundary_state(self) -> str:
        lower_distance = self.target - self.min_value
        upper_distance = self.max_value - self.target

        if lower_distance <= 0:
            return "AT_MIN"

        if upper_distance <= 0:
            return "AT_MAX"

        if self.warning_margin > 0:
            if lower_distance < self.warning_margin:
                return "NEAR_MIN"

            if upper_distance < self.warning_margin:
                return "NEAR_MAX"

        return "NORMAL"

class FullArmController:
    def __init__(
        self,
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

        self.last_pos: Optional[Tuple[float, float, float]] = None
        self.last_euler: Optional[Tuple[float, float, float]] = None
        self.was_enabled = False

    def update(self, pos: Tuple[float, float, float], euler: Tuple[float, float, float], enabled: bool) -> None:
        if not enabled:
            self.was_enabled = False
            self.last_pos = None
            self.last_euler = None
            return

        if not self.was_enabled or self.last_pos is None or self.last_euler is None:
            self.last_pos = pos
            self.last_euler = euler
            self.was_enabled = True
            return

        lx, ly, lz = self.last_pos
        cx, cy, cz = pos

        lr, lp, lyaw = self.last_euler
        cr, cp, cyaw = euler

        dx = cx - lx
        dy = cy - ly
        dz = cz - lz

        d_roll = angle_delta(cr, lr)
        d_pitch = angle_delta(cp, lp)
        d_yaw = angle_delta(cyaw, lyaw)

        self.last_pos = pos
        self.last_euler = euler

        self.pan.apply_delta(self.sign_pan * dx * self.pos_scale)
        self.lift.apply_delta(self.sign_lift * dy * self.pos_scale)
        self.elbow.apply_delta(self.sign_elbow * dz * self.pos_scale)

        flex_delta = select_axis_delta(self.wrist_flex_axis, d_roll, d_pitch, d_yaw)
        yaw_delta = select_axis_delta(self.wrist_yaw_axis, d_roll, d_pitch, d_yaw)
        roll_delta = select_axis_delta(self.wrist_roll_axis, d_roll, d_pitch, d_yaw)

        self.wrist_flex.apply_delta(self.sign_wrist_flex * flex_delta * self.rot_scale)
        self.wrist_yaw.apply_delta(self.sign_wrist_yaw * yaw_delta * self.rot_scale)
        self.wrist_roll.apply_delta(self.sign_wrist_roll * roll_delta * self.rot_scale)

    def hold_from_observation(self, obs: Dict[str, Any]) -> None:
        """
        将所有关节目标更新为机器人当前实际位置。

        用于：
        1. 松开 grip
        2. UDP 超时
        3. 安全停止

        这里必须使用实际 observation，而不是继续保持旧 target。
        """
        joints = (
            self.pan,
            self.lift,
            self.elbow,
            self.wrist_flex,
            self.wrist_yaw,
            self.wrist_roll,
        )

        for joint in joints:
            if joint.key not in obs:
                raise RuntimeError(
                    f"Cannot freeze joint because observation is missing: {joint.key}"
                )

            # 冻结必须使用当前实际位置，不要使用旧目标
            joint.target = float(obs[joint.key])

        # 清空手柄相对控制参考
        # 下次重新按 grip 时，会重新记录手柄初始姿态，不会突然跳动
        self.was_enabled = False
        self.last_pos = None
        self.last_euler = None

    def targets(self) -> Dict[str, float]:
        return {
            self.pan.key: self.pan.target,
            self.lift.key: self.lift.target,
            self.elbow.key: self.elbow.target,
            self.wrist_flex.key: self.wrist_flex.target,
            self.wrist_yaw.key: self.wrist_yaw.target,
            self.wrist_roll.key: self.wrist_roll.target,
        }

    def debug(self) -> str:
        return (
            f"pan={self.pan.target:.3f}, "
            f"lift={self.lift.target:.3f}, "
            f"elbow={self.elbow.target:.3f}, "
            f"wrist_flex={self.wrist_flex.target:.3f}, "
            f"wrist_yaw={self.wrist_yaw.target:.3f}, "
            f"wrist_roll={self.wrist_roll.target:.3f}"
        )
    def print_limit_state(self) -> None:
        print(
            f"[LIMIT] "
            f"pan={self.pan.boundary_state()} "
            f"lift={self.lift.boundary_state()} "
            f"elbow={self.elbow.boundary_state()} "
            f"flex={self.wrist_flex.boundary_state()} "
            f"yaw={self.wrist_yaw.boundary_state()} "
            f"roll={self.wrist_roll.boundary_state()}"
        )


@dataclass
class SafeGripperController:
    key: str
    target: float

    open_pos: float
    close_pos: float

    hard_min: float
    hard_max: float

    close_step: float
    open_step: float
    curve_gamma: float

    def update(self, trigger: float) -> None:
        """根据 Trigger 模拟量平滑控制夹爪。"""

        trigger = clamp(float(trigger), 0.0, 1.0)

        # 对机械连杆的非线性进行补偿。
        # gamma < 1：中前段闭合更多，减小最后一小段 Trigger 的突变。
        mapped_trigger = trigger ** self.curve_gamma

        desired = (
            self.open_pos
            + mapped_trigger * (self.close_pos - self.open_pos)
        )

        desired = clamp(
            desired,
            self.hard_min,
            self.hard_max,
        )

        delta = desired - self.target

        # 当前实测：数值减小表示闭合
        if delta < 0:
            max_step = self.close_step
        else:
            max_step = self.open_step

        delta = clamp(
            delta,
            -max_step,
            max_step,
        )

        self.target = clamp(
            self.target + delta,
            self.hard_min,
            self.hard_max,
        )

    def hold_from_observation(
        self,
        obs: Dict[str, Any],
    ) -> None:
        """将目标同步为夹爪当前真实位置。"""

        if self.key not in obs:
            return

        self.target = clamp(
            float(obs[self.key]),
            self.hard_min,
            self.hard_max,
        )

    def debug(self) -> str:
        return (
            f"key={self.key}, "
            f"target={self.target:.3f}, "
            f"range=[{self.hard_min:.3f},"
            f"{self.hard_max:.3f}]"
        )

def make_joint(
    obs: Dict[str, Any],
    name: str,
    key: str,
    safe_range: float,
    max_step: float,
    warning_margin: float = 0.0,
) -> JointTarget:
    if key not in obs:
        raise RuntimeError(
            f"Joint key not found in observation: {key}"
        )

    cur = float(obs[key])

    return JointTarget(
        name=name,
        key=key,
        target=cur,
        min_value=cur - float(safe_range),
        max_value=cur + float(safe_range),
        max_step=float(max_step),
        warning_margin=float(warning_margin),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Quest UDP -> AlohaMini full right arm bridge")

    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5005)
    parser.add_argument("--udp-timeout", type=float, default=0.5, help="超过该秒数未收到 Quest UDP 数据时进入安全停止",)
    parser.add_argument("--estop-file", default="/tmp/alohamini_estop", help="该文件存在时触发软件急停，并锁存到程序重启",)
    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")

    parser.add_argument("--hand", choices=["right", "left"], default="right")
    parser.add_argument("--enable-key", default=None)
    parser.add_argument("--enable-threshold", type=float, default=0.5)

    parser.add_argument("--pan-key", default="arm_right_shoulder_pan.pos")
    parser.add_argument("--lift-key", default="arm_right_shoulder_lift.pos")
    parser.add_argument("--elbow-key", default="arm_right_elbow_flex.pos")
    parser.add_argument("--wrist-flex-key", default="arm_right_wrist_flex.pos")
    parser.add_argument("--wrist-yaw-key", default="arm_right_wrist_yaw.pos")

    # 注意：由于你确认源码映射反了，实际 wrist_roll 默认用 arm_right_gripper.pos
    parser.add_argument("--wrist-roll-key", default="arm_right_gripper.pos")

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

    # 方向符号
    parser.add_argument("--sign-pan", type=float, default=1.0)
    parser.add_argument("--sign-lift", type=float, default=1.0)
    parser.add_argument("--sign-elbow", type=float, default=1.0)
    parser.add_argument("--sign-wrist-flex", type=float, default=1.0)
    parser.add_argument("--sign-wrist-yaw", type=float, default=1.0)
    parser.add_argument("--sign-wrist-roll", type=float, default=1.0)

    # 旋转轴映射。你刚刚确认 flex 用 roll 更敏感，所以默认 flex=roll。
    parser.add_argument("--wrist-flex-axis", choices=["roll", "pitch", "yaw"], default="roll")
    parser.add_argument("--wrist-yaw-axis", choices=["roll", "pitch", "yaw"], default="yaw")
    parser.add_argument("--wrist-roll-axis", choices=["roll", "pitch", "yaw"], default="pitch")

    # 可选夹爪
    parser.add_argument("--enable-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-keys", action="store_true")
    parser.add_argument("--reset-on-start", action="store_true", help="启动 Quest 控制前，先调用初始位脚本缓慢复位右臂",)
    parser.add_argument("--reset-duration", type=float, default=6.0, help="右臂复位到初始位所需时间，单位为秒",)
    parser.add_argument("--gripper-key", default="arm_right_wrist_roll.pos", help="实际夹爪对应的动作键",)
    parser.add_argument("--gripper-trigger-key", default="r_trigger", help="控制夹爪开合的 Quest Trigger 字段",)
    parser.add_argument("--gripper-open-pos", type=float, default=60.0, help="夹爪安全张开位置",)
    parser.add_argument("--gripper-close-pos", type=float, default=-15.0, help="夹爪安全闭合位置",)
    parser.add_argument("--gripper-hard-min", type=float, default=-16.0, help="夹爪软件硬下限",)
    parser.add_argument("--gripper-hard-max", type=float, default=62.0, help="夹爪软件硬上限",)
    parser.add_argument("--gripper-close-step", type=float, default=0.35, help="每个控制周期夹爪闭合的最大变化量",)
    parser.add_argument("--gripper-open-step", type=float, default=0.60, help="每个控制周期夹爪张开的最大变化量",)
    parser.add_argument("--gripper-curve-gamma", type=float, default=1.0, help=("夹爪 Trigger 曲线指数；""1.0 为线性，小于 1.0 会让夹爪在前半程闭合得更多"),)
    return parser.parse_args()

def run_initial_pose_reset(args) -> bool:
    """在 Quest 控制启动前调用现有的右臂初始位复位脚本。"""

    if not args.reset_on_start:
        return False

    if args.dry_run:
        print("[RESET] dry-run 模式，跳过真机初始位复位")
        return False

    reset_script = Path(__file__).with_name(
        "right_arm_initial_pose.py"
    )

    if not reset_script.exists():
        raise FileNotFoundError(
            f"找不到初始位复位脚本：{reset_script}"
        )

    print()
    print("=" * 60)
    print("[RESET] 即将把右机械臂缓慢移动到预设初始位")
    print("[RESET] 请确认机械臂周围没有障碍物")
    print("[RESET] 请松开 Quest 右手柄 Grip")
    print("[RESET] 请确保有人能够随时断电")
    print("=" * 60)

    confirm = input("确认开始复位？输入 y 后回车：").strip().lower()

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

    print(f"[RESET] 执行命令：{' '.join(command)}")

    try:
        subprocess.run(
            command,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"初始位复位脚本执行失败，退出码：{exc.returncode}"
        ) from exc

    # 等待旧脚本断开与 Host 的连接
    time.sleep(0.5)

    print("[RESET] 初始位复位完成")
    print("[RESET] 后续必须先松开 Grip，才能重新使能 Quest 控制")

    return True

def get_observation_or_fail(robot):
    """读取机器人状态；通信异常时立即退出控制程序。"""
    try:
        return robot.get_observation()
    except Exception as exc:
        print(
            "[SAFETY][HOST_FAULT] "
            f"读取机器人状态失败：{type(exc).__name__}: {exc}"
        )
        print(
            "[SAFETY][HOST_FAULT] "
            "停止 Quest 控制，请检查 Host 后重新启动程序"
        )
        raise SystemExit(1) from exc

def send_action_or_fail(robot, action) -> None:
    """发送动作；机器人通信异常时停止控制程序。"""
    try:
        robot.send_action(action)
    except RecursionError:
        # 编程错误，不应该伪装成 Host 通信故障
        raise
    except Exception as exc:
        print(
            "[SAFETY][HOST_FAULT] "
            f"发送机器人动作失败：{type(exc).__name__}: {exc}"
        )
        print(
            "[SAFETY][HOST_FAULT] "
            "停止 Quest 控制，请检查 Host 后重新启动程序"
        )
        raise SystemExit(1) from exc

def hold_current_pose(
    robot,
    obs,
    ctrl,
    gripper_ctrl,
    args,
) -> None:
    """把所有受控目标同步到机器人当前实际位置并发送保持动作。"""

    ctrl.hold_from_observation(obs)

    if args.enable_gripper and gripper_ctrl is not None:
        gripper_ctrl.hold_from_observation(obs)

    action = build_safe_action_from_observation(robot, obs)

    for key, value in ctrl.targets().items():
        action[key] = float(value)

    if args.enable_gripper and gripper_ctrl is not None:
        action[gripper_ctrl.key] = float(gripper_ctrl.target)

    send_action_or_fail(robot, action)

def main() -> None:
    args = parse_args()

    reset_completed = run_initial_pose_reset(args)

    prefix = "r" if args.hand == "right" else "l"
    enable_key = args.enable_key or f"{prefix}_grip"

    x_key = f"{prefix}_x"
    y_key = f"{prefix}_y"
    z_key = f"{prefix}_z"
    qx_key = f"{prefix}_rx"
    qy_key = f"{prefix}_ry"
    qz_key = f"{prefix}_rz"
    qw_key = f"{prefix}_rw"

    period = 1.0 / max(args.fps, 0.1)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.listen_host, args.listen_port))
    sock.settimeout(args.udp_timeout)

    print(f"[UDP] Listening on {args.listen_host}:{args.listen_port}")
    print(f"[CTRL] hand={args.hand}, enable_key={enable_key}, threshold={args.enable_threshold}")
    print("[CTRL] Controlling 6 arm joints. Gripper optional.")
    print(f"[CTRL] wrist_roll_key={args.wrist_roll_key}")
    print(f"[CTRL] gripper_enabled={args.enable_gripper}, gripper_key={args.gripper_key}")
    print(f"[CTRL] axes: flex={args.wrist_flex_axis}, yaw={args.wrist_yaw_axis}, roll={args.wrist_roll_axis}")
    print(f"[CTRL] pos_scale={args.pos_scale}, rot_scale={args.rot_scale}, fps={args.fps}")

    robot = None
    scale=0.5#警戒区域缩放系数

    if not args.dry_run:
        cfg = make_robot_config(args.remote_ip, args.robot_model)
        robot = LeKiwiClient(cfg)
        print("[ROBOT] Connecting to LeKiwi host...")
        robot.connect()
        print("[ROBOT] Connected.")
        obs = get_observation_or_fail(robot)        

        if args.print_keys:
            print("\n=== ACTION FEATURES ===")
            for k in robot.action_features.keys():
                print(k)
            print("\n=== OBSERVATION KEYS ===")
            for k in obs.keys():
                print(k, "=", obs[k])
            print("=" * 60)

        required_keys = [
            args.pan_key,
            args.lift_key,
            args.elbow_key,
            args.wrist_flex_key,
            args.wrist_yaw_key,
            args.wrist_roll_key,
        ]
        if args.enable_gripper:
            required_keys.append(args.gripper_key)

        for key in required_keys:
            if key not in robot.action_features:
                raise RuntimeError(f"Key not in action_features: {key}")
            if key not in obs:
                raise RuntimeError(f"Key not in observation: {key}")

        pan = make_joint(
            obs,
            "pan",
            args.pan_key,
            args.safe_pan,
            args.max_step_arm,
            warning_margin=8.0*scale,
        )

        lift = make_joint(
            obs,
            "lift",
            args.lift_key,
            args.safe_lift,
            args.max_step_arm,
            warning_margin=6.0*scale,
        )

        elbow = make_joint(
            obs,
            "elbow",
            args.elbow_key,
            args.safe_elbow,
            args.max_step_arm,
            warning_margin=6.0*scale,
        )

        wrist_flex = make_joint(
            obs,
            "wrist_flex",
            args.wrist_flex_key,
            args.safe_wrist_flex,
            args.max_step_wrist,
            warning_margin=4.0*scale,
        )

        wrist_yaw = make_joint(
            obs,
            "wrist_yaw",
            args.wrist_yaw_key,
            args.safe_wrist_yaw,
            args.max_step_wrist,
            warning_margin=4.0*scale,
        )

        wrist_roll = make_joint(
            obs,
            "wrist_roll",
            args.wrist_roll_key,
            args.safe_wrist_roll,
            args.max_step_wrist_roll,
            warning_margin=2.0*scale,
        )

        gripper_ctrl = None

    if args.enable_gripper:
        if args.gripper_key not in obs:
            raise RuntimeError(
                "找不到夹爪 observation key："
                f"{args.gripper_key}"
            )

        initial_gripper_pos = float(
            obs[args.gripper_key]
        )

        gripper_ctrl = SafeGripperController(
            key=args.gripper_key,
            target=clamp(
                initial_gripper_pos,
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
        )

        print(
            "[INIT][GRIPPER] "
            f"key={gripper_ctrl.key}, "
            f"current={initial_gripper_pos:.3f}, "
            f"open={gripper_ctrl.open_pos:.3f}, "
            f"close={gripper_ctrl.close_pos:.3f}, "
            f"hard_range=[{gripper_ctrl.hard_min:.3f}, "
            f"{gripper_ctrl.hard_max:.3f}]"
        )
    else:
        pan = JointTarget("pan", args.pan_key, 0, -args.safe_pan, args.safe_pan, args.max_step_arm, warning_margin=8.0*scale)
        lift = JointTarget("lift", args.lift_key, 0, -args.safe_lift, args.safe_lift, args.max_step_arm, warning_margin=6.0*scale)
        elbow = JointTarget("elbow", args.elbow_key, 0, -args.safe_elbow, args.safe_elbow, args.max_step_arm, warning_margin=6.0*scale)
        wrist_flex = JointTarget("wrist_flex", args.wrist_flex_key, 0, -args.safe_wrist_flex, args.safe_wrist_flex, args.max_step_wrist, warning_margin=4.0*scale)
        wrist_yaw = JointTarget("wrist_yaw", args.wrist_yaw_key, 0, -args.safe_wrist_yaw, args.safe_wrist_yaw, args.max_step_wrist, warning_margin=4.0*scale)
        wrist_roll = JointTarget("wrist_roll", args.wrist_roll_key, 0, -args.safe_wrist_roll, args.safe_wrist_roll, args.max_step_wrist_roll, warning_margin=2.0*scale)
        gripper_ctrl = None

    ctrl = FullArmController(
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

    print("[INIT] Safe ranges:")
    for j in (pan, lift, elbow, wrist_flex, wrist_yaw, wrist_roll):
        print(f"  {j.name:>12s}: {j.key}, current={j.target:.3f}, range=[{j.min_value:.3f}, {j.max_value:.3f}], max_step={j.max_step}")

    latest_payload = None
    latest_addr = None

    # 使用 monotonic，不受系统时间修改影响
    last_packet_time: Optional[float] = None
    last_send = 0.0
    last_limit_log_time = 0.0

    # 上一帧是否真正启用了机械臂控制
    previous_enabled = False

    # UDP 超时锁
    timeout_latched = False
    timeout_reported = False
    timeout_wait_reported = False

    # 启动复位后的 Grip 释放锁
    must_release_after_reset = reset_completed
    reset_wait_reported = False

    # 软件急停锁
    estop_file = Path(args.estop_file)
    estop_latched = False
    estop_reported = False

    last_limit_log_time = 0.0


    try:
        while True:
            # ============================================================
            # 1. 接收最新 UDP 数据
            # ============================================================
            try:
                data, addr = sock.recvfrom(65535)
                payload = json.loads(data.decode("utf-8"))

                if isinstance(payload, dict):
                    latest_payload = payload
                    latest_addr = addr
                    last_packet_time = time.monotonic()

            except socket.timeout:
                pass

            except Exception as exc:
                print("[UDP][WARN]", exc)

            now = time.monotonic()

            # ============================================================
            # 2. 控制循环限频
            # ============================================================
            if now - last_send < period:
                continue

            last_send = now

            # ============================================================
            # 3. 最高优先级：检测并锁存软件急停
            # ============================================================
            if estop_file.exists():
                estop_latched = True

            # 真机模式下，每轮只读取一次 observation
            obs = None

            if not args.dry_run:
                assert robot is not None
                obs = get_observation_or_fail(robot)

            # ============================================================
            # 4. 处理软件急停
            # ============================================================
            if estop_latched:
                if not estop_reported:
                    print()
                    print("=" * 60)
                    print("[SAFETY][ESTOP] 软件急停已触发")
                    print(f"[SAFETY][ESTOP] 触发文件：{estop_file}")
                    print("[SAFETY][ESTOP] 控制已锁存")
                    print("[SAFETY][ESTOP] 必须重启 safe_bridge 才能恢复")
                    print("=" * 60)

                    estop_reported = True

                if args.dry_run:
                    ctrl.update(
                        pos=(0.0, 0.0, 0.0),
                        euler=(0.0, 0.0, 0.0),
                        enabled=False,
                    )
                else:
                    assert robot is not None
                    assert obs is not None

                    hold_current_pose(
                        robot,
                        obs,
                        ctrl,
                        gripper_ctrl,
                        args,
                    )

                previous_enabled = False
                continue

            # ============================================================
            # 5. 还从未收到 Quest 数据
            # ============================================================
            if latest_payload is None or last_packet_time is None:
                continue

            # ============================================================
            # 6. UDP 超时检测
            # ============================================================
            udp_timeout = (
                now - last_packet_time
            ) > args.udp_timeout

            if udp_timeout:
                timeout_latched = True
                timeout_wait_reported = False

                if not timeout_reported:
                    print(
                        "[SAFETY][UDP_TIMEOUT] "
                        f"超过 {now - last_packet_time:.3f}s "
                        "未收到 Quest 数据，冻结机械臂"
                    )
                    timeout_reported = True

                if args.dry_run:
                    ctrl.update(
                        pos=(0.0, 0.0, 0.0),
                        euler=(0.0, 0.0, 0.0),
                        enabled=False,
                    )
                else:
                    assert robot is not None
                    assert obs is not None

                    hold_current_pose(
                        robot,
                        obs,
                        ctrl,
                        gripper_ctrl,
                        args,
                    )

                previous_enabled = False
                continue

            # UDP 当前已经恢复
            timeout_reported = False

            # ============================================================
            # 7. 解析 Quest 数据
            # ============================================================
            hand_pos = (
                get_float(latest_payload, x_key, 0.0),
                get_float(latest_payload, y_key, 0.0),
                get_float(latest_payload, z_key, 0.0),
            )

            qx = get_float(latest_payload, qx_key, 0.0)
            qy = get_float(latest_payload, qy_key, 0.0)
            qz = get_float(latest_payload, qz_key, 0.0)
            qw = get_float(latest_payload, qw_key, 1.0)

            euler = quat_to_euler(qx, qy, qz, qw)

            enable_val = get_float(
                latest_payload,
                enable_key,
                0.0,
            )

            raw_enabled = (
                enable_val >= args.enable_threshold
            )

            # ============================================================
            # 8. UDP 恢复后的 Grip 释放锁
            # ============================================================
            if timeout_latched:
                if raw_enabled:
                    if not timeout_wait_reported:
                        print(
                            "[SAFETY][WAIT_RELEASE] "
                            "UDP 已恢复，但 Grip 仍处于按下状态；"
                            "请先松开 Grip"
                        )
                        timeout_wait_reported = True

                else:
                    timeout_latched = False
                    timeout_wait_reported = False

                    print(
                        "[SAFETY][REARMED] "
                        "已检测到 Grip 松开；"
                        "再次按下后才能恢复控制"
                    )

                # 无论 Grip 是否已经松开，本轮均保持当前位置
                if args.dry_run:
                    ctrl.update(
                        hand_pos,
                        euler,
                        False,
                    )
                else:
                    assert robot is not None
                    assert obs is not None

                    hold_current_pose(
                        robot,
                        obs,
                        ctrl,
                        gripper_ctrl,
                        args,
                    )

                previous_enabled = False
                continue

            # ============================================================
            # 9. 启动复位后的 Grip 释放锁
            # ============================================================
            if must_release_after_reset:
                if raw_enabled:
                    if not reset_wait_reported:
                        print(
                            "[SAFETY][WAIT_RELEASE_AFTER_RESET] "
                            "复位已经完成，但 Grip 仍处于按下状态；"
                            "请先松开 Grip"
                        )
                        reset_wait_reported = True

                else:
                    must_release_after_reset = False
                    reset_wait_reported = False

                    print(
                        "[SAFETY][RESET_REARMED] "
                        "已检测到 Grip 松开；"
                        "再次按下 Grip 后可开始控制"
                    )

                # 复位锁处理期间始终保持当前位置
                if args.dry_run:
                    ctrl.update(
                        hand_pos,
                        euler,
                        False,
                    )
                else:
                    assert robot is not None
                    assert obs is not None

                    hold_current_pose(
                        robot,
                        obs,
                        ctrl,
                        gripper_ctrl,
                        args,
                    )

                previous_enabled = False
                continue

            # ============================================================
            # 10. 进入正常控制状态
            # ============================================================
            enabled = raw_enabled
            # 每轮都初始化，避免 Grip 未使能时变量没有赋值
            trigger_val = 0.0
            mapped_trigger_val = 0.0

            if args.enable_gripper and gripper_ctrl is not None:
                trigger_val = get_float(
                    latest_payload,
                    args.gripper_trigger_key,
                    0.0,
                )

                trigger_val = clamp(
                    float(trigger_val),
                    0.0,
                    1.0,
                )

                mapped_trigger_val = (
                    trigger_val ** args.gripper_curve_gamma
                )

            # ============================================================
            # 11. dry-run 流程
            # ============================================================
            if args.dry_run:
                ctrl.update(
                    hand_pos,
                    euler,
                    enabled,
                )

                if now - last_limit_log_time >= 1.0:
                    ctrl.print_limit_state()
                    last_limit_log_time = now

                print(
                    f"[DRY] from={latest_addr} "
                    f"enabled={enabled} "
                    f"raw_enabled={raw_enabled} "
                    f"enable={enable_val:.3f} "
                    f"pos=({hand_pos[0]:.3f},"
                    f"{hand_pos[1]:.3f},"
                    f"{hand_pos[2]:.3f}) "
                    f"euler=({euler[0]:.3f},"
                    f"{euler[1]:.3f},"
                    f"{euler[2]:.3f}) "
                    f"{ctrl.debug()}"
                )

                previous_enabled = enabled
                continue

            # 从这里开始均为真机流程
            assert robot is not None
            assert obs is not None

            # ============================================================
            # 12. Grip 从按下变成松开：冻结实际位置
            # ============================================================
            grip_released = (
                previous_enabled and not enabled
            )

            if grip_released:
                ctrl.hold_from_observation(obs)

                if (
                    args.enable_gripper
                    and gripper_ctrl is not None
                    and gripper_ctrl.key in obs
                ):
                    gripper_ctrl.target = float(
                        obs[gripper_ctrl.key]
                    )

                print(
                    "[SAFETY][GRIP_RELEASED] "
                    "机械臂目标已同步到当前实际位置"
                )

            # ============================================================
            # 13. 更新控制目标
            # ============================================================
            if enabled:
                ctrl.update(
                    hand_pos,
                    euler,
                    True,
                )

                if (
                    args.enable_gripper
                    and gripper_ctrl is not None
                ):
                    gripper_ctrl.update(trigger_val)

            else:
                ctrl.update(
                    hand_pos,
                    euler,
                    False,
                )
                    

            # ============================================================
            # 14. 构造并发送动作
            # ============================================================
            action = build_safe_action_from_observation(
                robot,
                obs,
            )

            for key, value in ctrl.targets().items():
                action[key] = float(value)

            if (
                args.enable_gripper
                and gripper_ctrl is not None
            ):
                action[gripper_ctrl.key] = float(
                    gripper_ctrl.target
                )

            send_action_or_fail(
                robot,
                action,
            )

            # ============================================================
            # 15. 周期日志
            # ============================================================
            if now - last_limit_log_time >= 1.0:
                ctrl.print_limit_state()
                last_limit_log_time = now

            previous_enabled = enabled

            grip_text = ""

            if (
                args.enable_gripper
                and gripper_ctrl is not None
            ):
                grip_text = (
                    f", gripper={gripper_ctrl.target:.3f}"
                    f", mapped_trigger={mapped_trigger_val:.3f}"
                    f", gripper_target={gripper_ctrl.target:.3f}"
                )

            print(
                f"[SEND] from={latest_addr} "
                f"enabled={enabled} "
                f"raw_enabled={raw_enabled} "
                f"timeout_latched={timeout_latched} "
                f"estop={estop_latched} "
                f"enable={enable_val:.3f} "
                f"pos=({hand_pos[0]:.3f},"
                f"{hand_pos[1]:.3f},"
                f"{hand_pos[2]:.3f}) "
                f"euler=({euler[0]:.3f},"
                f"{euler[1]:.3f},"
                f"{euler[2]:.3f}) "
                f"{ctrl.debug()}"
                f"{grip_text}"
            )

    except KeyboardInterrupt:
        print("\n[EXIT] KeyboardInterrupt")
    finally:
        try:
            sock.close()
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