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

import base64
import argparse
import json
import logging
import time
import sys

import cv2
import zmq

from .config_lekiwi import LeKiwiConfig, LeKiwiHostConfig
from .lekiwi import CameraUnavailableError, LeKiwi


class LeKiwiHost:
    def __init__(self, config: LeKiwiHostConfig):
        self.zmq_context = zmq.Context()
        self.zmq_cmd_socket = self.zmq_context.socket(zmq.PULL)
        self.zmq_cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_cmd_socket.bind(f"tcp://*:{config.port_zmq_cmd}")

        self.zmq_observation_socket = self.zmq_context.socket(zmq.PUSH)
        self.zmq_observation_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_observation_socket.bind(f"tcp://*:{config.port_zmq_observations}")

        self.connection_time_s = config.connection_time_s
        self.watchdog_timeout_ms = config.watchdog_timeout_ms
        self.max_loop_freq_hz = config.max_loop_freq_hz

    def disconnect(self):
        self.zmq_observation_socket.close()
        self.zmq_cmd_socket.close()
        self.zmq_context.term()
 

def main():
    parser = argparse.ArgumentParser(description="Run AlohaMini LeKiwi host process")
    parser.add_argument(
        "--robot_model",
        type=str,
        default="alohamini1",
        choices=["alohamini1", "alohamini2", "alohamini2pro"],
        help=(
            "Robot model — drives arm DOF, motor models, lift motor, and lead screw pitch.\n"
            "  alohamini1   : so-arm-5dof,  all sts3215,               lift sts3215, lead=84 mm/rev\n"
            "  alohamini2   : am-arm-6dof,  sts3215/sts3095,            lift sts3095, lead=131 mm/rev\n"
            "  alohamini2pro: am-arm-6dof,  sts3250/sts3095 (upgraded), lift sts3095, lead=131 mm/rev"
        ),
    )
    parser.add_argument(
        "--no_follower",
        action="store_true",
        help="Do not connect follower arms, only operate the base and lift. Use together with --no_leader on the teleoperate side.",
    )
    parser.add_argument(
        "--left-port",
        type=str,
        default=None,
        help=(
            "覆盖左总线串口（默认使用 LeKiwiConfig.left_port）。"
            "推荐传 /dev/serial/by-id/... 路径，避免 USB 重新枚举后左右互换。"
        ),
    )
    parser.add_argument(
        "--right-port",
        type=str,
        default=None,
        help=(
            "覆盖右总线串口（默认使用 LeKiwiConfig.right_port）。"
            "推荐传 /dev/serial/by-id/... 路径，避免 USB 重新枚举后左右互换。"
        ),
    )
    parser.add_argument(
        "--current-diag-path",
        type=str,
        default=None,
        help=(
            "阶段一诊断输出（JSONL）：逐电机电流、位置/目标关联与反馈时序。"
            "默认关闭；只读记录，不改变保护判定。"
        ),
    )
    parser.add_argument(
        "--no-lift",
        action="store_true",
        help=(
            "禁用升降轴：跳过归零，保持扭矩关闭并忽略升降指令。"
            "用于升降保持策略尚未验证时测试双臂/底盘。"
        ),
    )
    parser.add_argument(
        "--camera-read-mode",
        choices=("async", "latest"),
        default="latest",
        help=(
            "相机读取方式。latest 直接取后台线程的最新帧，不等待下一帧，"
            "避免视频帧率拖慢动作控制；async 保持原有逐帧等待行为。"
        ),
    )
    parser.add_argument(
        "--max-loop-freq",
        type=int,
        default=30,
        help="命令循环频率上限（Hz）。动作流畅度主要受此值和 Bridge --fps 影响。",
    )
    parser.add_argument(
        "--obs-publish-hz",
        type=float,
        default=20.0,
        help="相机/观测的编码与发布频率（Hz），与命令循环解耦。",
    )
    args = parser.parse_args()

    logging.info("Configuring LeKiwi")
    robot_config = LeKiwiConfig()
    robot_config.id = "AlohaMiniRobot"
    robot_config.robot_model = args.robot_model
    robot_config.no_follower = args.no_follower
    if args.left_port:
        robot_config.left_port = args.left_port
    if args.right_port:
        robot_config.right_port = args.right_port
    robot_config.current_diagnostics_path = args.current_diag_path
    robot_config.lift_enabled = not args.no_lift
    robot_config.camera_read_mode = args.camera_read_mode
    if args.no_follower:
        logging.info("no_follower mode: follower arms will not connect, only base and lift operate.")
    if args.no_lift:
        logging.info("Lift disabled: homing skipped, torque stays off, lift commands ignored.")
    robot = LeKiwi(robot_config)


    logging.info("Connecting AlohaMini")
    try:
        robot.connect()
    except Exception:
        logging.exception(
            "AlohaMini connect failed; stopping here. "
            "The lift is left stopped at velocity 0 (torque may remain enabled)."
        )
        raise

    logging.info("Starting HostAgent")
    host_config = LeKiwiHostConfig()
    host_config.max_loop_freq_hz = args.max_loop_freq
    host = LeKiwiHost(host_config)

    last_cmd_time = time.time()
    watchdog_active = False
    publish_interval_s = 1.0 / max(args.obs_publish_hz, 0.1)
    last_publish_mono = 0.0
    logging.info("Waiting for commands...")

    try:
        # Business logic
        start = time.perf_counter()
        duration = 0

        while duration < host.connection_time_s:
            loop_start_time = time.time()
            loop_start_perf = time.perf_counter()
            command_received = False
            try:
                msg = host.zmq_cmd_socket.recv_string(zmq.NOBLOCK)
                data = dict(json.loads(msg))
                #print(f"Received action: {data}")   # debug
                _action_sent = robot.send_action(data)
                command_received = True

                last_cmd_time = time.time()
                watchdog_active = False
            except zmq.Again:
                pass
            except Exception as e:
                logging.exception("Message fetching failed: %s", e)
            t_after_cmd = time.perf_counter()

            now = time.time()
            if (now - last_cmd_time > host.watchdog_timeout_ms / 1000) and not watchdog_active:
                logging.warning(
                    f"Command not received for more than {host.watchdog_timeout_ms} milliseconds. Stopping the base."
                )
                watchdog_active = True
                robot.stop_motion()


            # 相机/观测编码与发布按 obs_publish_hz 限频，和命令循环解耦：
            # 相机帧率不再决定动作更新频率。
            t_after_obs = t_after_cmd
            t_after_encode = t_after_cmd
            t_after_publish = t_after_cmd

            now_mono = time.monotonic()
            if now_mono - last_publish_mono >= publish_interval_s:
                try:
                    last_observation = robot.get_observation()
                except CameraUnavailableError as exc:
                    # 相机持续无画面：lekiwi 已尝试停底盘/升降，这里干净退出，
                    # 不再以 traceback 方式终止，避免掩盖原始故障。
                    logging.error("Camera unavailable; stopping host: %s", exc)
                    break
                last_publish_mono = now_mono
                t_after_obs = time.perf_counter()

                # Encode ndarrays to base64 strings
                for cam_key, _ in robot.cameras.items():
                    ret, buffer = cv2.imencode(
                        ".jpg", last_observation[cam_key], [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                    )
                    if ret:
                        last_observation[cam_key] = base64.b64encode(buffer).decode("utf-8")
                    else:
                        last_observation[cam_key] = ""
                t_after_encode = time.perf_counter()

                # Send the observation to the remote agent
                try:
                    host.zmq_observation_socket.send_string(json.dumps(last_observation), flags=zmq.NOBLOCK)
                except zmq.Again:
                    logging.info("Dropping observation, no client connected")
                t_after_publish = time.perf_counter()

            # Ensure a short sleep to avoid overloading the CPU.
            elapsed = time.time() - loop_start_time

            time.sleep(max(1 / host.max_loop_freq_hz - elapsed, 0))

            if robot.diagnostics is not None:
                robot.diagnostics.record_loop(
                    loop_kind="host",
                    loop_ms=(time.perf_counter() - loop_start_perf) * 1e3,
                    command_received=command_received,
                    watchdog_active=watchdog_active,
                    cmd_and_send_ms=(t_after_cmd - loop_start_perf) * 1e3,
                    observation_ms=(t_after_obs - t_after_cmd) * 1e3,
                    encode_ms=(t_after_encode - t_after_obs) * 1e3,
                    publish_ms=(t_after_publish - t_after_encode) * 1e3,
                    loop_tail_ms=(time.perf_counter() - t_after_publish) * 1e3,
                )

            duration = time.perf_counter() - start
        print("Cycle time reached.")

    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        print("Shutting down AlohaMini Host.")
        # 始终尝试释放资源。不能只依赖 robot.is_connected：
        # 相机掉线时该属性为 False，但串口总线仍可能开着、扭矩仍使能。
        # disconnect 内部已对单条总线/相机失败做了容错。
        try:
            robot.disconnect()
        except Exception:
            logging.exception("AlohaMini disconnect failed")
        try:
            host.disconnect()
        except Exception:
            logging.exception("Host disconnect failed")

    logging.info("Finished AlohaMini cleanly")


if __name__ == "__main__":
    main()
