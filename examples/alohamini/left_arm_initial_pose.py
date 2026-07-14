#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保存并复位 AlohaMini 左臂初始姿态。

保存：
python examples/alohamini/left_arm_initial_pose.py --save

复位：
python examples/alohamini/left_arm_initial_pose.py \
  --reset \
  --duration 10 \
  --fps 14
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

from lerobot.robots.alohamini import (
    LeKiwiClient,
    LeKiwiClientConfig,
)


# 左侧已通过真机确认：
# arm_left_gripper.pos 实际控制 wrist_roll。
# arm_left_wrist_roll.pos 实际控制夹爪，因此不在左臂复位列表中。
LEFT_ARM_KEYS = (
    "arm_left_shoulder_pan.pos",
    "arm_left_shoulder_lift.pos",
    "arm_left_elbow_flex.pos",
    "arm_left_wrist_flex.pos",
    "arm_left_wrist_yaw.pos",
    "arm_left_gripper.pos",
)

DEFAULT_POSE_FILE = Path(__file__).with_name(
    "left_arm_initial_pose.json"
)


def make_robot_config(
    remote_ip: str,
    robot_model: str,
) -> LeKiwiClientConfig:
    """兼容不同版本的 LeKiwiClientConfig。"""

    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="left_arm_initial_pose",
            robot_model=robot_model,
        )
    except TypeError:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="left_arm_initial_pose",
        )


def require_finite(value: Any, key: str) -> float:
    result = float(value)

    if not math.isfinite(result):
        raise RuntimeError(
            f"关节数据不是有效有限数值：{key}={result}"
        )

    return result


def read_arm_pose(
    observation: Dict[str, Any],
) -> Dict[str, float]:
    """从 observation 中提取左臂六关节位置。"""

    pose: Dict[str, float] = {}

    for key in LEFT_ARM_KEYS:
        if key not in observation:
            raise RuntimeError(
                f"observation 中不存在左臂关节：{key}"
            )

        pose[key] = require_finite(
            observation[key],
            key,
        )

    return pose


def build_hold_action(
    robot: LeKiwiClient,
    observation: Dict[str, Any],
) -> Dict[str, float]:
    """
    根据当前 observation 构造全机器人保持动作。

    左臂关节稍后会被插值目标覆盖；
    底盘速度和升降速度强制清零。
    """

    action: Dict[str, float] = {}
    missing: list[str] = []

    for key in robot.action_features.keys():
        if key not in observation:
            missing.append(key)
            continue

        action[key] = require_finite(
            observation[key],
            key,
        )

    if missing:
        raise RuntimeError(
            "action 与 observation 字段不一致，"
            f"缺少字段：{missing}"
        )

    for key in (
        "x.vel",
        "y.vel",
        "theta.vel",
        "lift_axis.vel",
    ):
        if key in action:
            action[key] = 0.0

    return action


def save_pose(
    robot: LeKiwiClient,
    pose_file: Path,
) -> None:
    """保存当前左臂真实位置。"""

    observation = robot.get_observation()
    joints = read_arm_pose(observation)

    print("=" * 70)
    print("[SAVE] 即将保存以下左臂初始姿态")

    for key, value in joints.items():
        print(f"[SAVE] {key}: {value:.6f}")

    print("=" * 70)

    confirm = input(
        "确认将当前姿态保存为左臂初始位？输入 y："
    ).strip().lower()

    if confirm not in {"y", "yes"}:
        print("[SAVE] 已取消")
        return

    payload = {
        "side": "left",
        "created_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "joint_positions": joints,
    }

    pose_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = pose_file.with_suffix(
        pose_file.suffix + ".tmp"
    )

    temporary_file.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary_file.replace(pose_file)

    print(f"[SAVE] 左臂初始位已保存：{pose_file}")


def load_pose(
    pose_file: Path,
) -> Dict[str, float]:
    """加载并检查左臂初始位文件。"""

    if not pose_file.exists():
        raise FileNotFoundError(
            f"找不到左臂初始位文件：{pose_file}"
        )

    payload = json.loads(
        pose_file.read_text(encoding="utf-8")
    )

    if not isinstance(payload, dict):
        raise RuntimeError("初始位文件格式错误")

    joints = payload.get("joint_positions")

    if not isinstance(joints, dict):
        raise RuntimeError(
            "初始位文件缺少 joint_positions"
        )

    result: Dict[str, float] = {}

    for key in LEFT_ARM_KEYS:
        if key not in joints:
            raise RuntimeError(
                f"初始位文件缺少关节：{key}"
            )

        result[key] = require_finite(
            joints[key],
            key,
        )

    return result


def smoothstep(value: float) -> float:
    """平滑起步、平滑停止的插值曲线。"""

    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def reset_pose(
    robot: LeKiwiClient,
    target_pose: Dict[str, float],
    duration: float,
    fps: float,
    skip_confirm: bool,
    dry_run: bool,
) -> None:
    """将左臂平滑插值到保存的初始位。"""

    if duration <= 0:
        raise ValueError("duration 必须大于 0")

    if fps <= 0:
        raise ValueError("fps 必须大于 0")

    start_observation = robot.get_observation()
    start_pose = read_arm_pose(start_observation)

    action_keys = set(robot.action_features.keys())

    for key in LEFT_ARM_KEYS:
        if key not in action_keys:
            raise RuntimeError(
                f"关节不在 action_features 中：{key}"
            )

    print("=" * 70)
    print("[RESET] 左臂初始位复位计划")

    for key in LEFT_ARM_KEYS:
        start = start_pose[key]
        target = target_pose[key]
        delta = target - start

        print(
            f"[RESET] {key}: "
            f"current={start:.6f}, "
            f"target={target:.6f}, "
            f"delta={delta:+.6f}"
        )

    print(
        f"[RESET] duration={duration:.2f}s, "
        f"fps={fps:.2f}"
    )
    print("=" * 70)

    if dry_run:
        print("[RESET] dry-run，仅显示计划，不发送动作")
        return

    if not skip_confirm:
        confirm = input(
            "确认开始左臂复位？输入 y："
        ).strip().lower()

        if confirm not in {"y", "yes"}:
            print("[RESET] 已取消")
            return

    # 其他关节固定在复位开始瞬间的位置，
    # 避免跟随 observation 噪声缓慢漂移。
    base_action = build_hold_action(
        robot,
        start_observation,
    )

    steps = max(
        1,
        int(round(duration * fps)),
    )

    period = 1.0 / fps

    print("[RESET] 开始平滑复位左臂")

    for index in range(steps + 1):
        progress = index / steps
        ratio = smoothstep(progress)

        action = dict(base_action)

        for key in LEFT_ARM_KEYS:
            start = start_pose[key]
            target = target_pose[key]

            action[key] = (
                start
                + (target - start) * ratio
            )

        robot.send_action(action)

        if (
            index == 0
            or index == steps
            or index % max(1, int(fps)) == 0
        ):
            print(
                f"[RESET] progress="
                f"{progress * 100:5.1f}%"
            )

        time.sleep(period)

    # 最终目标额外保持几帧。
    final_action = dict(base_action)

    for key in LEFT_ARM_KEYS:
        final_action[key] = target_pose[key]

    for _ in range(max(3, int(fps * 0.3))):
        robot.send_action(final_action)
        time.sleep(period)

    final_observation = robot.get_observation()
    final_pose = read_arm_pose(final_observation)

    print("=" * 70)
    print("[RESET] 左臂复位完成")

    for key in LEFT_ARM_KEYS:
        error = final_pose[key] - target_pose[key]

        print(
            f"[RESET] {key}: "
            f"actual={final_pose[key]:.6f}, "
            f"target={target_pose[key]:.6f}, "
            f"error={error:+.6f}"
        )

    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="保存或复位 AlohaMini 左臂初始姿态"
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--save",
        action="store_true",
        help="将当前左臂姿态保存为初始位",
    )

    mode.add_argument(
        "--reset",
        action="store_true",
        help="缓慢复位到已经保存的左臂初始位",
    )

    parser.add_argument(
        "--pose-file",
        type=Path,
        default=DEFAULT_POSE_FILE,
    )

    parser.add_argument(
        "--remote-ip",
        default="127.0.0.1",
    )

    parser.add_argument(
        "--robot-model",
        default="alohamini2",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=14.0,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示复位计划，不发送动作",
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="跳过复位脚本内部的二次确认",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = make_robot_config(
        args.remote_ip,
        args.robot_model,
    )

    robot = LeKiwiClient(config)

    try:
        print("[ROBOT] 正在连接 LeKiwi Host")
        robot.connect()
        print("[ROBOT] 已连接")

        if args.save:
            save_pose(
                robot,
                args.pose_file,
            )
        else:
            target_pose = load_pose(
                args.pose_file,
            )

            reset_pose(
                robot=robot,
                target_pose=target_pose,
                duration=args.duration,
                fps=args.fps,
                skip_confirm=args.yes,
                dry_run=args.dry_run,
            )

    finally:
        try:
            if robot.is_connected:
                robot.disconnect()
                print("[ROBOT] 已断开")
        except Exception:
            pass


if __name__ == "__main__":
    main()