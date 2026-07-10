#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import time
from pathlib import Path
from typing import Dict

from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig


DEFAULT_POSE_FILE = "/nvme/lerobot_alohamini/examples/alohamini/right_arm_initial_pose.json"

# 注意：
# 这里用的是源码 action key。
# 你已经确认 right_wrist_roll 和 gripper 实际映射反了，
# 所以这里两个都保存/复位，避免某一个停在极限。
RIGHT_ARM_KEYS = [
    "arm_right_shoulder_pan.pos",
    "arm_right_shoulder_lift.pos",
    "arm_right_elbow_flex.pos",
    "arm_right_wrist_flex.pos",
    "arm_right_wrist_yaw.pos",
    "arm_right_gripper.pos",       # 实际可能是 wrist_roll
    "arm_right_wrist_roll.pos",    # 实际可能是 gripper
]


def make_robot_config(remote_ip: str, robot_model: str):
    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="right_arm_initial_pose",
            robot_model=robot_model,
        )
    except TypeError:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="right_arm_initial_pose",
        )


def build_safe_action_from_observation(robot, obs: Dict) -> Dict[str, float]:
    action = {}
    missing = []

    for key in robot.action_features.keys():
        if key not in obs:
            missing.append(key)
        else:
            action[key] = float(obs[key])

    if missing:
        raise RuntimeError(
            "Action/observation keys mismatch. Missing keys: " + str(missing)
        )

    for key in ("x.vel", "y.vel", "theta.vel"):
        if key in action:
            action[key] = 0.0

    return action


def save_pose(robot, pose_file: str):
    obs = robot.get_observation()

    pose = {}
    for key in RIGHT_ARM_KEYS:
        if key not in obs:
            raise RuntimeError(f"Key not found in observation: {key}")
        pose[key] = float(obs[key])

    path = Path(pose_file)
    path.write_text(json.dumps(pose, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[SAVE] Initial pose saved to: {pose_file}")
    print(json.dumps(pose, indent=2, ensure_ascii=False))


def load_pose(pose_file: str) -> Dict[str, float]:
    path = Path(pose_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Pose file not found: {pose_file}\n"
            f"请先运行 --save 保存初始位。"
        )

    pose = json.loads(path.read_text(encoding="utf-8"))

    for key in RIGHT_ARM_KEYS:
        if key not in pose:
            raise RuntimeError(f"Pose file missing key: {key}")

    return {k: float(v) for k, v in pose.items()}


def reset_pose(robot, pose_file: str, duration: float, fps: float):
    target_pose = load_pose(pose_file)
    obs = robot.get_observation()

    start_pose = {}
    for key in RIGHT_ARM_KEYS:
        if key not in obs:
            raise RuntimeError(f"Key not found in observation: {key}")
        start_pose[key] = float(obs[key])

    steps = max(1, int(duration * fps))
    sleep_time = 1.0 / fps

    print(f"[RESET] Moving to initial pose in {duration:.1f}s, steps={steps}")

    for i in range(1, steps + 1):
        alpha = i / steps

        obs = robot.get_observation()
        action = build_safe_action_from_observation(robot, obs)

        for key in RIGHT_ARM_KEYS:
            start = start_pose[key]
            target = target_pose[key]
            value = start + (target - start) * alpha
            action[key] = float(value)

        robot.send_action(action)

        print(
            f"[RESET] step {i}/{steps} "
            f"alpha={alpha:.2f}"
        )

        time.sleep(sleep_time)

    print("[RESET] Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")
    parser.add_argument("--pose-file", default=DEFAULT_POSE_FILE)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", action="store_true", help="保存当前姿态为初始位")
    mode.add_argument("--reset", action="store_true", help="缓慢回到已保存的初始位")

    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--fps", type=float, default=10.0)

    args = parser.parse_args()

    cfg = make_robot_config(args.remote_ip, args.robot_model)
    robot = LeKiwiClient(cfg)

    try:
        robot.connect()

        if args.save:
            save_pose(robot, args.pose_file)

        if args.reset:
            reset_pose(
                robot=robot,
                pose_file=args.pose_file,
                duration=args.duration,
                fps=args.fps,
            )

    finally:
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    main()
