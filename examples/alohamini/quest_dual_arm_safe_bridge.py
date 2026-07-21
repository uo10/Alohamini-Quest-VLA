#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quest/Unity UDP -> AlohaMini 双臂安全控制桥接脚本。

核心设计：
- 单进程监听一份 Quest UDP JSON，同时解析左右手。
- 单个 LeKiwiClient，每周期只读取一次 observation。
- 左右 Grip、Trigger、启动解锁互相独立。
- 左右目标合并后，每周期最多调用一次 robot.send_action()。
- 所有稳定参数保留为命令行默认值，可继续在启动命令中覆盖。

当前默认硬件映射：
左臂：
  arm_left_wrist_flex.pos -> 实际 flex
  arm_left_gripper.pos    -> 实际 yaw（ID7）
  arm_left_wrist_roll.pos -> 实际 roll（ID6 故障，默认 sign=0）
  arm_left_wrist_yaw.pos  -> 实际夹爪（ID5，42~98，硬边界 40~100）
右臂：
  arm_right_gripper.pos    -> 实际 roll
  arm_right_wrist_roll.pos -> 实际夹爪（-16~60，硬边界 -18~62）

运行前：
  python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2

先做 dry-run：
  python examples/alohamini/quest_dual_arm_safe_bridge.py \
    --enable-left --enable-right --dry-run
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from lerobot.robots.alohamini import LeKiwiClient

# 复用已经真机验证的单臂控制器、安全夹爪与基础函数。
from quest_arm_safe_bridge import (
    FullArmController,
    JointTarget,
    SafeGripperController,
    get_float,
    get_observation_or_fail,
    make_robot_config,
    quat_to_euler,
    send_action_or_fail,
    should_log,
)

Vec3 = Tuple[float, float, float]
AXES = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class SideConfig:
    side: str
    display: str
    quest_prefix: str
    enabled: bool
    enable_gripper: bool
    enable_key: str
    trigger_key: str
    enable_threshold: float
    pan_key: str
    lift_key: str
    elbow_key: str
    wrist_flex_key: str
    wrist_yaw_key: str
    wrist_roll_key: str
    gripper_key: str
    pos_scale: float
    rot_scale: float
    max_step_arm: float
    max_step_wrist: float
    max_step_wrist_roll: float
    safe_pan: float
    safe_lift: float
    safe_elbow: float
    safe_wrist_flex: float
    safe_wrist_yaw: float
    safe_wrist_roll: float
    warning_scale: float
    sign_pan: float
    sign_lift: float
    sign_elbow: float
    sign_wrist_flex: float
    sign_wrist_yaw: float
    sign_wrist_roll: float
    wrist_flex_axis: str
    wrist_yaw_axis: str
    wrist_roll_axis: str
    gripper_open_pos: float
    gripper_close_pos: float
    gripper_hard_min: float
    gripper_hard_max: float
    gripper_close_step: float
    gripper_open_step: float
    gripper_curve_gamma: float
    gripper_motion_window: int
    gripper_motion_epsilon: float
    gripper_block_error: float
    gripper_unload_backoff: float
    gripper_unload_frames: int
    gripper_unload_tolerance: float
    gripper_hold_preload_min: float
    gripper_hold_preload_max: float
    gripper_release_deadband: float

    @property
    def x_key(self) -> str:
        return f"{self.quest_prefix}_x"

    @property
    def y_key(self) -> str:
        return f"{self.quest_prefix}_y"

    @property
    def z_key(self) -> str:
        return f"{self.quest_prefix}_z"

    @property
    def qx_key(self) -> str:
        return f"{self.quest_prefix}_rx"

    @property
    def qy_key(self) -> str:
        return f"{self.quest_prefix}_ry"

    @property
    def qz_key(self) -> str:
        return f"{self.quest_prefix}_rz"

    @property
    def qw_key(self) -> str:
        return f"{self.quest_prefix}_rw"


@dataclass(frozen=True)
class QuestSample:
    position: Vec3
    euler: Vec3
    enable_value: float
    raw_enabled: bool
    trigger: float


@dataclass
class SideRuntime:
    previous_enabled: bool = False
    startup_locked: bool = True
    startup_wait_reported: bool = False
    startup_release_frames: int = 0


@dataclass
class SideBundle:
    config: SideConfig
    controller: FullArmController
    gripper: Optional[SafeGripperController]
    runtime: SideRuntime = field(default_factory=SideRuntime)


@dataclass
class DualRuntime:
    timeout_latched: bool = False
    timeout_reported: bool = False
    timeout_wait_reported: bool = False
    timeout_release_frames: int = 0
    estop_latched: bool = False
    estop_reported: bool = False
    last_cycle_time: float = 0.0
    last_status_log_time: float = 0.0
    last_limit_log_time: float = 0.0
    last_sent_positions: Dict[str, float] = field(default_factory=dict)


def add_side_args(parser: argparse.ArgumentParser, side: str, d: Dict[str, Any]) -> None:
    p = f"--{side}"
    parser.add_argument(f"--enable-{side}", action="store_true")

    g = parser.add_mutually_exclusive_group()
    g.add_argument(f"{p}-enable-gripper", dest=f"{side}_enable_gripper", action="store_true")
    g.add_argument(f"{p}-disable-gripper", dest=f"{side}_enable_gripper", action="store_false")
    parser.set_defaults(**{f"{side}_enable_gripper": True})

    parser.add_argument(f"{p}-enable-key", default=d["enable_key"])
    parser.add_argument(f"{p}-trigger-key", default=d["trigger_key"])
    parser.add_argument(f"{p}-enable-threshold", type=float, default=0.5)

    for name in ("pan_key", "lift_key", "elbow_key", "wrist_flex_key", "wrist_yaw_key", "wrist_roll_key", "gripper_key"):
        parser.add_argument(f"{p}-{name.replace('_', '-')}", default=d[name])

    for name in ("pos_scale", "rot_scale", "max_step_arm", "max_step_wrist", "max_step_wrist_roll",
                 "safe_pan", "safe_lift", "safe_elbow", "safe_wrist_flex", "safe_wrist_yaw", "safe_wrist_roll",
                 "warning_scale", "sign_pan", "sign_lift", "sign_elbow", "sign_wrist_flex", "sign_wrist_yaw",
                 "sign_wrist_roll", "gripper_open_pos", "gripper_close_pos", "gripper_hard_min", "gripper_hard_max",
                 "gripper_close_step", "gripper_open_step", "gripper_curve_gamma"):
        parser.add_argument(f"{p}-{name.replace('_', '-')}", type=float, default=d[name])

    parser.add_argument(f"{p}-wrist-flex-axis", choices=AXES, default=d["wrist_flex_axis"])
    parser.add_argument(f"{p}-wrist-yaw-axis", choices=AXES, default=d["wrist_yaw_axis"])
    parser.add_argument(f"{p}-wrist-roll-axis", choices=AXES, default=d["wrist_roll_axis"])

    parser.add_argument(f"{p}-gripper-motion-window", type=int, default=6)
    parser.add_argument(f"{p}-gripper-motion-epsilon", type=float, default=0.15)
    parser.add_argument(f"{p}-gripper-block-error", type=float, default=1.0)
    parser.add_argument(f"{p}-gripper-unload-backoff", type=float, default=1.0)
    parser.add_argument(f"{p}-gripper-unload-frames", type=int, default=4)
    parser.add_argument(f"{p}-gripper-unload-tolerance", type=float, default=0.20)
    parser.add_argument(f"{p}-gripper-hold-preload-min", type=float, default=0.0)
    parser.add_argument(f"{p}-gripper-hold-preload-max", type=float, default=0.15)
    parser.add_argument(f"{p}-gripper-release-deadband", type=float, default=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quest UDP -> AlohaMini 双臂安全控制桥接脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=5005)
    parser.add_argument("--udp-timeout", type=float, default=0.5)
    parser.add_argument("--estop-file", default="/tmp/alohamini_estop")
    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-keys", action="store_true")
    parser.add_argument("--reset-on-start", action="store_true")
    parser.add_argument("--reset-left", action="store_true")
    parser.add_argument("--reset-right", action="store_true")
    parser.add_argument("--reset-duration", type=float, default=12.0)
    parser.add_argument("--reset-fps", type=float, default=10.0)
    parser.add_argument("--startup-release-seconds", type=float, default=0.3)
    parser.add_argument("--status-log-interval", type=float, default=0.25)
    parser.add_argument("--limit-log-interval", type=float, default=1.0)
    parser.add_argument("--change-epsilon", type=float, default=1e-3)

    left = {
        "enable_key": "l_grip", "trigger_key": "l_trigger",
        "pan_key": "arm_left_shoulder_pan.pos", "lift_key": "arm_left_shoulder_lift.pos",
        "elbow_key": "arm_left_elbow_flex.pos", "wrist_flex_key": "arm_left_wrist_flex.pos",
        "wrist_yaw_key": "arm_left_gripper.pos", "wrist_roll_key": "arm_left_wrist_roll.pos",
        "gripper_key": "arm_left_wrist_yaw.pos",
        "pos_scale": 80.0, "rot_scale": 80.0,
        "max_step_arm": 4.0, "max_step_wrist": 1.5, "max_step_wrist_roll": 0.1,
        "safe_pan": 80.0, "safe_lift": 60.0, "safe_elbow": 60.0,
        "safe_wrist_flex": 35.0, "safe_wrist_yaw": 55.0, "safe_wrist_roll": 1.0,
        "warning_scale": 1.0,
        "sign_pan": 1.0, "sign_lift": 1.0, "sign_elbow": 1.0,
        "sign_wrist_flex": -1.0, "sign_wrist_yaw": -1.0, "sign_wrist_roll": 0.0,
        "wrist_flex_axis": "roll", "wrist_yaw_axis": "yaw", "wrist_roll_axis": "pitch",
        "gripper_open_pos": 98.0, "gripper_close_pos": 42.0,
        "gripper_hard_min": 40.0, "gripper_hard_max": 100.0,
        "gripper_close_step": 3.0, "gripper_open_step": 3.5, "gripper_curve_gamma": 0.40,
    }
    right = {
        "enable_key": "r_grip", "trigger_key": "r_trigger",
        "pan_key": "arm_right_shoulder_pan.pos", "lift_key": "arm_right_shoulder_lift.pos",
        "elbow_key": "arm_right_elbow_flex.pos", "wrist_flex_key": "arm_right_wrist_flex.pos",
        "wrist_yaw_key": "arm_right_wrist_yaw.pos", "wrist_roll_key": "arm_right_gripper.pos",
        "gripper_key": "arm_right_wrist_roll.pos",
        "pos_scale": 80.0, "rot_scale": 120.0,
        "max_step_arm": 4.0, "max_step_wrist": 3.0, "max_step_wrist_roll": 1.0,
        "safe_pan": 60.0, "safe_lift": 45.0, "safe_elbow": 45.0,
        "safe_wrist_flex": 60.0, "safe_wrist_yaw": 60.0, "safe_wrist_roll": 20.0,
        "warning_scale": 0.5,
        "sign_pan": 1.0, "sign_lift": 1.0, "sign_elbow": 1.0,
        "sign_wrist_flex": 1.0, "sign_wrist_yaw": 1.0, "sign_wrist_roll": 1.0,
        "wrist_flex_axis": "roll", "wrist_yaw_axis": "yaw", "wrist_roll_axis": "pitch",
        "gripper_open_pos": 60.0, "gripper_close_pos": -16.0,
        "gripper_hard_min": -18.0, "gripper_hard_max": 62.0,
        "gripper_close_step": 3.0, "gripper_open_step": 3.5, "gripper_curve_gamma": 0.40,
    }
    add_side_args(parser, "left", left)
    add_side_args(parser, "right", right)
    return parser.parse_args()


def sv(args: argparse.Namespace, side: str, name: str) -> Any:
    return getattr(args, f"{side}_{name}")


def build_side_config(args: argparse.Namespace, side: str) -> SideConfig:
    q = "l" if side == "left" else "r"
    display = "左" if side == "left" else "右"
    return SideConfig(
        side=side,
        display=display,
        quest_prefix=q,
        enabled=bool(getattr(args, f"enable_{side}")),
        enable_gripper=bool(sv(args, side, "enable_gripper")),
        enable_key=str(sv(args, side, "enable_key")),
        trigger_key=str(sv(args, side, "trigger_key")),
        enable_threshold=float(sv(args, side, "enable_threshold")),
        pan_key=str(sv(args, side, "pan_key")),
        lift_key=str(sv(args, side, "lift_key")),
        elbow_key=str(sv(args, side, "elbow_key")),
        wrist_flex_key=str(sv(args, side, "wrist_flex_key")),
        wrist_yaw_key=str(sv(args, side, "wrist_yaw_key")),
        wrist_roll_key=str(sv(args, side, "wrist_roll_key")),
        gripper_key=str(sv(args, side, "gripper_key")),
        pos_scale=float(sv(args, side, "pos_scale")),
        rot_scale=float(sv(args, side, "rot_scale")),
        max_step_arm=float(sv(args, side, "max_step_arm")),
        max_step_wrist=float(sv(args, side, "max_step_wrist")),
        max_step_wrist_roll=float(sv(args, side, "max_step_wrist_roll")),
        safe_pan=float(sv(args, side, "safe_pan")),
        safe_lift=float(sv(args, side, "safe_lift")),
        safe_elbow=float(sv(args, side, "safe_elbow")),
        safe_wrist_flex=float(sv(args, side, "safe_wrist_flex")),
        safe_wrist_yaw=float(sv(args, side, "safe_wrist_yaw")),
        safe_wrist_roll=float(sv(args, side, "safe_wrist_roll")),
        warning_scale=float(sv(args, side, "warning_scale")),
        sign_pan=float(sv(args, side, "sign_pan")),
        sign_lift=float(sv(args, side, "sign_lift")),
        sign_elbow=float(sv(args, side, "sign_elbow")),
        sign_wrist_flex=float(sv(args, side, "sign_wrist_flex")),
        sign_wrist_yaw=float(sv(args, side, "sign_wrist_yaw")),
        sign_wrist_roll=float(sv(args, side, "sign_wrist_roll")),
        wrist_flex_axis=str(sv(args, side, "wrist_flex_axis")),
        wrist_yaw_axis=str(sv(args, side, "wrist_yaw_axis")),
        wrist_roll_axis=str(sv(args, side, "wrist_roll_axis")),
        gripper_open_pos=float(sv(args, side, "gripper_open_pos")),
        gripper_close_pos=float(sv(args, side, "gripper_close_pos")),
        gripper_hard_min=float(sv(args, side, "gripper_hard_min")),
        gripper_hard_max=float(sv(args, side, "gripper_hard_max")),
        gripper_close_step=float(sv(args, side, "gripper_close_step")),
        gripper_open_step=float(sv(args, side, "gripper_open_step")),
        gripper_curve_gamma=float(sv(args, side, "gripper_curve_gamma")),
        gripper_motion_window=int(sv(args, side, "gripper_motion_window")),
        gripper_motion_epsilon=float(sv(args, side, "gripper_motion_epsilon")),
        gripper_block_error=float(sv(args, side, "gripper_block_error")),
        gripper_unload_backoff=float(sv(args, side, "gripper_unload_backoff")),
        gripper_unload_frames=int(sv(args, side, "gripper_unload_frames")),
        gripper_unload_tolerance=float(sv(args, side, "gripper_unload_tolerance")),
        gripper_hold_preload_min=float(sv(args, side, "gripper_hold_preload_min")),
        gripper_hold_preload_max=float(sv(args, side, "gripper_hold_preload_max")),
        gripper_release_deadband=float(sv(args, side, "gripper_release_deadband")),
    )


def validate_config(c: SideConfig) -> None:
    positive = {
        "max_step_arm": c.max_step_arm,
        "max_step_wrist": c.max_step_wrist,
        "max_step_wrist_roll": c.max_step_wrist_roll,
        "safe_pan": c.safe_pan,
        "safe_lift": c.safe_lift,
        "safe_elbow": c.safe_elbow,
        "safe_wrist_flex": c.safe_wrist_flex,
        "safe_wrist_yaw": c.safe_wrist_yaw,
        "safe_wrist_roll": c.safe_wrist_roll,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{c.side}-{name.replace('_', '-')} 必须大于 0")
    if not 0 <= c.enable_threshold <= 1:
        raise ValueError(f"--{c.side}-enable-threshold 必须位于 [0,1]")
    if c.warning_scale < 0:
        raise ValueError(f"--{c.side}-warning-scale 不能小于 0")

    keys = [c.pan_key, c.lift_key, c.elbow_key, c.wrist_flex_key, c.wrist_yaw_key, c.wrist_roll_key]
    if c.enable_gripper:
        keys.append(c.gripper_key)
    duplicate = sorted({key for key in keys if keys.count(key) > 1})
    if duplicate:
        raise ValueError(f"{c.display}臂存在重复控制键：{duplicate}")

    if not c.enable_gripper:
        return
    if not (c.gripper_hard_min <= c.gripper_close_pos < c.gripper_open_pos <= c.gripper_hard_max):
        raise ValueError(f"{c.display}夹爪必须满足 hard_min <= close < open <= hard_max")
    if c.gripper_close_step <= 0 or c.gripper_open_step <= 0 or c.gripper_curve_gamma <= 0:
        raise ValueError(f"{c.display}夹爪步长和 gamma 必须大于 0")
    if c.gripper_motion_window < 3 or c.gripper_motion_epsilon < 0 or c.gripper_block_error <= 0:
        raise ValueError(f"{c.display}夹爪受阻检测参数非法")
    if c.gripper_unload_backoff < 0 or c.gripper_unload_frames <= 0 or c.gripper_unload_tolerance < 0:
        raise ValueError(f"{c.display}夹爪卸力参数非法")
    if c.gripper_hold_preload_min < 0 or c.gripper_hold_preload_max < c.gripper_hold_preload_min:
        raise ValueError(f"{c.display}夹爪预压力参数非法")
    if c.gripper_release_deadband < 0:
        raise ValueError(f"{c.display}夹爪 release_deadband 不能小于 0")


def validate_args(args: argparse.Namespace, configs: Tuple[SideConfig, ...]) -> None:
    if not any(c.enabled for c in configs):
        raise ValueError("至少指定 --enable-left 或 --enable-right")
    for name in ("fps", "udp_timeout", "reset_duration", "reset_fps"):
        if float(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} 必须大于 0")
    for name in ("startup_release_seconds", "status_log_interval", "limit_log_interval", "change_epsilon"):
        if float(getattr(args, name)) < 0:
            raise ValueError(f"--{name.replace('_', '-')} 不能小于 0")
    for c in configs:
        if c.enabled:
            validate_config(c)

    all_keys: list[str] = []
    for c in configs:
        if not c.enabled:
            continue
        all_keys += [c.pan_key, c.lift_key, c.elbow_key, c.wrist_flex_key, c.wrist_yaw_key, c.wrist_roll_key]
        if c.enable_gripper:
            all_keys.append(c.gripper_key)
    duplicate = sorted({key for key in all_keys if all_keys.count(key) > 1})
    if duplicate:
        raise ValueError(f"双臂存在重复控制键：{duplicate}")


def run_resets(args: argparse.Namespace, configs: Tuple[SideConfig, ...]) -> None:
    if not args.reset_on_start:
        return
    if args.dry_run:
        print("[RESET] dry-run，跳过真机归位")
        return

    explicit = args.reset_left or args.reset_right
    if explicit:
        selected = [s for s, yes in (("left", args.reset_left), ("right", args.reset_right)) if yes]
    else:
        selected = [c.side for c in configs if c.enabled]
    if not selected:
        return

    print("=" * 72)
    print("[RESET] 依次归位：" + " -> ".join("左臂" if s == "left" else "右臂" for s in selected))
    print("[RESET] 请松开左右 Grip，清空双臂周围障碍物，并准备随时断电")
    print("=" * 72)
    if input("确认开始归位？输入 y：").strip().lower() not in {"y", "yes"}:
        raise SystemExit("用户取消归位")

    base = Path(__file__).resolve().parent
    for side in selected:
        script = base / ("left_arm_initial_pose.py" if side == "left" else "right_arm_initial_pose.py")
        if not script.exists():
            raise FileNotFoundError(f"找不到归位脚本：{script}")
        command = [
            sys.executable, str(script), "--reset",
            "--duration", str(args.reset_duration),
            "--fps", str(args.reset_fps),
            "--remote-ip", str(args.remote_ip),
            "--robot-model", str(args.robot_model),
        ]
        if side == "left":
            command.append("--yes")
        print(f"[RESET] {'左臂' if side == 'left' else '右臂'}：{' '.join(command)}")
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{side} 归位失败，退出码 {exc.returncode}") from exc
        time.sleep(0.7)
    print("[RESET] 归位完成")


def make_joint(observation: Optional[Dict[str, Any]], name: str, key: str,
               safe_range: float, max_step: float, warning: float) -> JointTarget:
    current = 0.0
    if observation is not None:
        if key not in observation:
            raise RuntimeError(f"observation 中不存在：{key}")
        current = float(observation[key])
    return JointTarget(
        name=name, key=key, target=current,
        min_value=current - safe_range,
        max_value=current + safe_range,
        max_step=max_step,
        warning_margin=max(0.0, warning),
    )


def build_bundle(c: SideConfig, observation: Optional[Dict[str, Any]]) -> SideBundle:
    w = c.warning_scale
    controller = FullArmController(
        pan=make_joint(observation, f"{c.side}_pan", c.pan_key, c.safe_pan, c.max_step_arm, 8 * w),
        lift=make_joint(observation, f"{c.side}_lift", c.lift_key, c.safe_lift, c.max_step_arm, 6 * w),
        elbow=make_joint(observation, f"{c.side}_elbow", c.elbow_key, c.safe_elbow, c.max_step_arm, 6 * w),
        wrist_flex=make_joint(observation, f"{c.side}_wrist_flex", c.wrist_flex_key, c.safe_wrist_flex, c.max_step_wrist, 4 * w),
        wrist_yaw=make_joint(observation, f"{c.side}_wrist_yaw", c.wrist_yaw_key, c.safe_wrist_yaw, c.max_step_wrist, 4 * w),
        wrist_roll=make_joint(observation, f"{c.side}_wrist_roll", c.wrist_roll_key, c.safe_wrist_roll, c.max_step_wrist_roll, 2 * w),
        pos_scale=c.pos_scale, rot_scale=c.rot_scale,
        sign_pan=c.sign_pan, sign_lift=c.sign_lift, sign_elbow=c.sign_elbow,
        sign_wrist_flex=c.sign_wrist_flex, sign_wrist_yaw=c.sign_wrist_yaw,
        sign_wrist_roll=c.sign_wrist_roll,
        wrist_flex_axis=c.wrist_flex_axis, wrist_yaw_axis=c.wrist_yaw_axis,
        wrist_roll_axis=c.wrist_roll_axis,
    )

    gripper: Optional[SafeGripperController] = None
    if c.enable_gripper:
        initial = c.gripper_open_pos if observation is None else float(observation[c.gripper_key])
        initial = max(c.gripper_hard_min, min(c.gripper_hard_max, initial))
        gripper = SafeGripperController(
            key=c.gripper_key, target=initial,
            open_pos=c.gripper_open_pos, close_pos=c.gripper_close_pos,
            hard_min=c.gripper_hard_min, hard_max=c.gripper_hard_max,
            close_step=c.gripper_close_step, open_step=c.gripper_open_step,
            curve_gamma=c.gripper_curve_gamma,
            motion_window=c.gripper_motion_window,
            motion_epsilon=c.gripper_motion_epsilon,
            block_error_threshold=c.gripper_block_error,
            unload_backoff=c.gripper_unload_backoff,
            unload_frames=c.gripper_unload_frames,
            unload_tolerance=c.gripper_unload_tolerance,
            hold_preload_min=c.gripper_hold_preload_min,
            hold_preload_max=c.gripper_hold_preload_max,
            release_deadband=c.gripper_release_deadband,
        )
    return SideBundle(c, controller, gripper)


def validate_robot_keys(robot: LeKiwiClient, obs: Dict[str, Any], bundles: Tuple[SideBundle, ...]) -> None:
    actions = set(robot.action_features.keys())
    for b in bundles:
        c = b.config
        required = [c.pan_key, c.lift_key, c.elbow_key, c.wrist_flex_key, c.wrist_yaw_key, c.wrist_roll_key]
        if b.gripper is not None:
            required.append(c.gripper_key)
        for key in required:
            if key not in actions:
                raise RuntimeError(f"action_features 中不存在：{key}")
            if key not in obs:
                raise RuntimeError(f"observation 中不存在：{key}")


def print_config(b: SideBundle) -> None:
    c = b.config
    print("=" * 72)
    print(f"[SIDE][{c.side}] Grip={c.enable_key}, Trigger={c.trigger_key}")
    print(f"[SIDE][{c.side}] pan={c.pan_key}, lift={c.lift_key}, elbow={c.elbow_key}")
    print(f"[SIDE][{c.side}] flex={c.wrist_flex_key}, yaw={c.wrist_yaw_key}")
    print(f"[SIDE][{c.side}] roll={c.wrist_roll_key}, sign={c.sign_wrist_roll}")
    if b.gripper is not None:
        print(f"[SIDE][{c.side}] gripper={c.gripper_key}, working=[{c.gripper_close_pos},{c.gripper_open_pos}], hard=[{c.gripper_hard_min},{c.gripper_hard_max}]")
    print("=" * 72)


def parse_sample(payload: Dict[str, Any], c: SideConfig) -> QuestSample:
    position = (
        get_float(payload, c.x_key, 0.0),
        get_float(payload, c.y_key, 0.0),
        get_float(payload, c.z_key, 0.0),
    )
    euler = quat_to_euler(
        get_float(payload, c.qx_key, 0.0),
        get_float(payload, c.qy_key, 0.0),
        get_float(payload, c.qz_key, 0.0),
        get_float(payload, c.qw_key, 1.0),
    )
    enable_value = get_float(payload, c.enable_key, 0.0)
    trigger = max(0.0, min(1.0, get_float(payload, c.trigger_key, 0.0)))
    return QuestSample(
        position=position,
        euler=euler,
        enable_value=enable_value,
        raw_enabled=enable_value >= c.enable_threshold,
        trigger=trigger,
    )


def capture_hold(bundle: SideBundle, observation: Dict[str, Any]) -> None:
    bundle.controller.capture_hold_targets(observation)
    if bundle.gripper is not None:
        bundle.gripper.capture_hold_target(observation)


def reset_refs(bundles: Tuple[SideBundle, ...]) -> None:
    for b in bundles:
        b.controller.reset_hand_reference()
        b.runtime.previous_enabled = False


def build_action(bundles: Tuple[SideBundle, ...]) -> Dict[str, float]:
    action: Dict[str, float] = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    for b in bundles:
        # active_targets() 会排除 sign=0 的 ID6，因此不会向故障 roll 写入目标。
        action.update(b.controller.active_targets())
        if b.gripper is not None:
            action[b.gripper.key] = float(b.gripper.target)
    return action


def send_combined(robot: LeKiwiClient, bundles: Tuple[SideBundle, ...], state: DualRuntime,
                  force: bool, epsilon: float) -> bool:
    action = build_action(bundles)
    positions = {k: float(v) for k, v in action.items() if k.endswith(".pos")}
    if not positions:
        return False
    changed = positions.keys() != state.last_sent_positions.keys()
    if not changed:
        changed = any(abs(v - state.last_sent_positions[k]) > epsilon for k, v in positions.items())
    if not force and not changed:
        return False
    send_action_or_fail(robot, action)
    state.last_sent_positions = dict(positions)
    return True


def update_startup_lock(bundle: SideBundle, sample: QuestSample, required: int) -> bool:
    s = bundle.runtime
    if not s.startup_locked:
        return False
    bundle.controller.reset_hand_reference()
    s.previous_enabled = False
    if sample.raw_enabled:
        s.startup_release_frames = 0
        if not s.startup_wait_reported:
            print(f"[SAFETY][{bundle.config.side}] Grip 仍按下，请先完全松开")
            s.startup_wait_reported = True
        return True
    s.startup_release_frames += 1
    if s.startup_release_frames < required:
        return True
    s.startup_locked = False
    s.startup_wait_reported = False
    s.startup_release_frames = 0
    print(f"[SAFETY][{bundle.config.side}] 已检测到 Grip 松开；再次按下后开始控制")
    return True


def process_side(bundle: SideBundle, sample: QuestSample, observation: Optional[Dict[str, Any]],
                 startup_required: int) -> Tuple[bool, Optional[str]]:
    if update_startup_lock(bundle, sample, startup_required):
        return False, None

    s = bundle.runtime
    enabled = sample.raw_enabled
    released = s.previous_enabled and not enabled
    force = False
    event: Optional[str] = None

    if released and observation is not None:
        capture_hold(bundle, observation)
        force = True
        print(f"[SAFETY][{bundle.config.side}] Grip 已释放，捕获真实位置并保持")

    if enabled:
        bundle.controller.update(sample.position, sample.euler, True)
        if bundle.gripper is not None:
            actual = bundle.gripper.target if observation is None else float(observation[bundle.gripper.key])
            event = bundle.gripper.update(sample.trigger, actual)
    else:
        bundle.controller.reset_hand_reference()

    s.previous_enabled = enabled
    return force, event


def print_status(bundles: Tuple[SideBundle, ...], samples: Dict[str, QuestSample],
                 observation: Optional[Dict[str, Any]], state: DualRuntime,
                 addr: Optional[Tuple[str, int]]) -> None:
    parts: list[str] = []
    for b in bundles:
        sample = samples[b.config.side]
        text = f"{b.config.side}:enabled={sample.raw_enabled},grip={sample.enable_value:.3f},{b.controller.debug()}"
        if b.gripper is not None:
            actual = b.gripper.target if observation is None else float(observation.get(b.gripper.key, b.gripper.target))
            text += (
                f",trigger={sample.trigger:.3f},gripper_actual={actual:.3f},"
                f"gripper_target={b.gripper.target:.3f},gripper_mode={b.gripper.mode}"
            )
        parts.append(text)
    print(f"[SEND] from={addr} timeout={state.timeout_latched} estop={state.estop_latched} | " + " | ".join(parts))


def main() -> None:
    args = parse_args()
    configs = (build_side_config(args, "left"), build_side_config(args, "right"))
    validate_args(args, configs)
    run_resets(args, configs)
    enabled_configs = tuple(c for c in configs if c.enabled)

    period = 1.0 / args.fps
    poll_timeout = min(0.05, max(0.01, args.udp_timeout / 5.0))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.listen_host, args.listen_port))
    sock.settimeout(poll_timeout)
    print(f"[UDP] Listening on {args.listen_host}:{args.listen_port}")
    print("[CTRL] enabled=" + ",".join(c.side for c in enabled_configs) + f", fps={args.fps}")

    robot: Optional[LeKiwiClient] = None
    observation: Optional[Dict[str, Any]] = None

    try:
        if not args.dry_run:
            # 沿用单臂脚本相同 client id，继续使用当前已验证标定。
            robot = LeKiwiClient(make_robot_config(args.remote_ip, args.robot_model))
            print("[ROBOT] Connecting to LeKiwi host...")
            robot.connect()
            print("[ROBOT] Connected.")
            observation = get_observation_or_fail(robot)
            if args.print_keys:
                print("\n=== ACTION FEATURES ===")
                for key in robot.action_features:
                    print(key)
                print("\n=== OBSERVATION KEYS ===")
                for key, value in observation.items():
                    print(key, "=", value)
                print("=" * 72)

        bundles = tuple(build_bundle(c, observation) for c in enabled_configs)
        if robot is not None and observation is not None:
            validate_robot_keys(robot, observation, bundles)
        for b in bundles:
            print_config(b)
            if observation is not None:
                capture_hold(b, observation)

        state = DualRuntime()
        estop_path = Path(args.estop_file)
        release_required = max(3, int(args.fps * args.startup_release_seconds))
        latest_payload: Optional[Dict[str, Any]] = None
        latest_addr: Optional[Tuple[str, int]] = None
        last_packet_time: Optional[float] = None

        print("[SAFETY][STARTUP_HOLD] 已捕获当前位置；左右 Grip 均需先松开再重新按下")

        while True:
            try:
                packet, address = sock.recvfrom(65535)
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
            if now - state.last_cycle_time < period:
                continue
            state.last_cycle_time = now

            # 一个双臂周期只读一次状态。
            if not args.dry_run:
                assert robot is not None
                observation = get_observation_or_fail(robot)

            # 软件急停：双臂同时冻结并锁存。
            if estop_path.exists() and not state.estop_latched:
                if observation is not None:
                    for b in bundles:
                        capture_hold(b, observation)
                    assert robot is not None
                    send_combined(robot, bundles, state, True, args.change_epsilon)
                state.estop_latched = True

            if state.estop_latched:
                if not state.estop_reported:
                    print("[SAFETY][ESTOP] 软件急停已锁存，必须重启程序才能恢复")
                    state.estop_reported = True
                reset_refs(bundles)
                continue

            if latest_payload is None or last_packet_time is None:
                continue

            samples = {b.config.side: parse_sample(latest_payload, b.config) for b in bundles}
            packet_age = now - last_packet_time

            # UDP 超时：捕获双臂真实位置，合并后只发送一次保持目标。
            if packet_age > args.udp_timeout:
                if not state.timeout_latched:
                    if observation is not None:
                        for b in bundles:
                            capture_hold(b, observation)
                        assert robot is not None
                        send_combined(robot, bundles, state, True, args.change_epsilon)
                    state.timeout_latched = True
                    state.timeout_wait_reported = False
                    state.timeout_release_frames = 0
                if not state.timeout_reported:
                    print(f"[SAFETY][UDP_TIMEOUT] {packet_age:.3f}s 未收到 Quest 数据，双臂已冻结")
                    state.timeout_reported = True
                reset_refs(bundles)
                continue

            state.timeout_reported = False

            # UDP 恢复：所有启用侧 Grip 连续松开后才重新解锁。
            if state.timeout_latched:
                reset_refs(bundles)
                all_released = all(not sample.raw_enabled for sample in samples.values())
                if all_released:
                    state.timeout_release_frames += 1
                else:
                    state.timeout_release_frames = 0
                    if not state.timeout_wait_reported:
                        print("[SAFETY][WAIT_RELEASE] UDP 已恢复，请先完全松开左右 Grip")
                        state.timeout_wait_reported = True
                if state.timeout_release_frames >= release_required:
                    state.timeout_latched = False
                    state.timeout_wait_reported = False
                    state.timeout_release_frames = 0
                    print("[SAFETY][REARMED] 已检测到左右 Grip 松开；再次按下后恢复控制")
                continue

            # 左右独立更新，最后统一合并发送。
            force = False
            for b in bundles:
                side_force, event = process_side(b, samples[b.config.side], observation, release_required)
                force = force or side_force
                if event is not None:
                    print(f"[GRIPPER][{b.config.side}] {event}")

            if not args.dry_run:
                assert robot is not None
                send_combined(robot, bundles, state, force, args.change_epsilon)

            if should_log(now, state.last_limit_log_time, args.limit_log_interval):
                for b in bundles:
                    print(f"[LIMIT][{b.config.side}] ", end="")
                    b.controller.print_limit_state()
                state.last_limit_log_time = now

            if should_log(now, state.last_status_log_time, args.status_log_interval):
                print_status(bundles, samples, observation, state, latest_addr)
                state.last_status_log_time = now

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