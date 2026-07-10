#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from lerobot.robots.alohamini import LeKiwiClient, LeKiwiClientConfig


def make_robot_config(remote_ip: str, robot_model: str):
    try:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="joint_map_test",
            robot_model=robot_model,
        )
    except TypeError:
        return LeKiwiClientConfig(
            remote_ip=remote_ip,
            id="joint_map_test",
        )


def build_safe_action_from_observation(robot, obs):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-ip", default="127.0.0.1")
    parser.add_argument("--robot-model", default="alohamini2")
    parser.add_argument("--key", required=True, help="要测试的 action key")
    parser.add_argument("--delta", type=float, default=2.0, help="单次测试变化量，建议 1~3")
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    cfg = make_robot_config(args.remote_ip, args.robot_model)
    robot = LeKiwiClient(cfg)
    robot.connect()

    try:
        obs = robot.get_observation()

        print("\n=== Available action keys ===")
        for k in robot.action_features.keys():
            print(k)

        if args.key not in robot.action_features:
            print(f"\nERROR: key 不在 action_features 中: {args.key}")
            return

        if args.key not in obs:
            print(f"\nERROR: key 不在 observation 中: {args.key}")
            return

        base = float(obs[args.key])
        print(f"\nTesting key: {args.key}")
        print(f"Current value: {base}")
        print(f"Delta: {args.delta}")
        print("\n确认机械臂周围安全。每一步按 Enter 执行，Ctrl+C 退出。")

        targets = [
            base,
            base + args.delta,
            base,
            base - args.delta,
            base,
        ]

        for target in targets:
            input(f"\n准备发送 {args.key} = {target:.3f}，按 Enter...")
            obs = robot.get_observation()
            action = build_safe_action_from_observation(robot, obs)
            action[args.key] = float(target)

            print(f"SEND {args.key} = {target:.3f}")
            robot.send_action(action)
            time.sleep(args.sleep)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if robot.is_connected:
            robot.disconnect()
            print("Disconnected.")


if __name__ == "__main__":
    main()
