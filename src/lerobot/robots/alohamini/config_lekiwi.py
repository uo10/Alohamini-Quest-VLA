
import json
import os
from pathlib import Path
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

from dataclasses import dataclass, field

from lerobot.cameras.configs import CameraConfig, Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

from ..config import RobotConfig


def lekiwi_cameras_config() -> dict[str, CameraConfig]:
    """从机器本地 JSON 文件加载 AlohaMini 五摄像头稳定映射。"""
    repo_root = Path(__file__).resolve().parents[4]
    mapping_path = Path(
        os.environ.get(
            "ALOHAMINI_CAMERA_CONFIG",
            repo_root / "config" / "alohamini_cameras.json",
        )
    )
    if not mapping_path.exists():
        # 首次安装时允许先运行映射工具；完成映射并重启 Host 后启用五路摄像头。
        return {}

    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    roles = payload.get("roles", payload)
    required = ("forward", "backward", "chest", "wrist_left", "wrist_right")
    missing = [camera_name for camera_name in required if camera_name not in roles]
    if missing:
        raise RuntimeError(
            f"摄像头映射 {mapping_path} 缺少：{missing}。"
            "请重新运行 examples/alohamini/camera_mapping_tool.py"
        )

    cameras: dict[str, CameraConfig] = {}
    for camera_name in required:
        item = roles[camera_name]
        raw_path = item["path"]
        index_or_path = int(raw_path) if str(raw_path).isdigit() else Path(raw_path)
        cameras[camera_name] = OpenCVCameraConfig(
            index_or_path=index_or_path,
            fps=int(item.get("fps", 20)),
            width=int(item.get("width", 640)),
            height=int(item.get("height", 480)),
            rotation=Cv2Rotation.NO_ROTATION,
            fourcc=str(item.get("fourcc", "MJPG")),
            warmup_s=int(item.get("warmup_s", 8)),
        )
    return cameras




@RobotConfig.register_subclass("lekiwi")
@dataclass
class LeKiwiConfig(RobotConfig):
    left_port: str = "/dev/ttyACM1"  # port to connect to the bus
    right_port: str = "/dev/ttyACM0"  # port to connect to the bus
    disable_torque_on_disconnect: bool = True
    # robot_model drives all hardware specs: arm DOF, motor models, lift motor, lead screw pitch.
    # alohamini1   – so-arm-5dof,  all sts3215,                  lift sts3215, lead=84 mm/rev
    # alohamini2   – am-arm-6dof,  sts3215/sts3095 (heavy joints), lift sts3095, lead=131 mm/rev
    # alohamini2pro– am-arm-6dof,  sts3250/sts3095 (heavy joints), lift sts3095, lead=131 mm/rev
    robot_model: str = "alohamini2"

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a list that is the same length as
    # the number of motors in your follower arms.
    max_relative_target: int | None = None

    # 阶段一诊断：写入逐电机电流与反馈时序的 JSONL 文件。
    # 默认关闭；只读记录，不改变任何保护判定或动作。
    current_diagnostics_path: str | None = None

    # "async": 逐帧等待（训练/回放保持原语义）
    # "latest": 直接取后台线程最新帧，避免相机帧率拖慢控制循环（遥操作 Host 使用）
    camera_read_mode: str = "async"

    cameras: dict[str, CameraConfig] = field(default_factory=lekiwi_cameras_config)

    # Set to `True` for backward compatibility with previous policies/dataset
    use_degrees: bool = False

    # When True, skip follower arms entirely (only base and lift operate).
    # Use together with --no_leader on the teleoperate side for base-only teleoperation.
    no_follower: bool = False

    # When False, skip lift homing and lift commands. Torque stays off and the
    # lift rests on its bottom stop. Use while the lift holding strategy is
    # being validated.
    lift_enabled: bool = True




@dataclass
class LeKiwiHostConfig:
    # Network Configuration
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556

    # Duration of the application
    connection_time_s: int = 6000

    # Watchdog: stop the robot if no command is received for over 1.5 seconds.
    watchdog_timeout_ms: int = 1500

    # If robot jitters decrease the frequency and monitor cpu load with `top` in cmd
    max_loop_freq_hz: int = 15




@RobotConfig.register_subclass("lekiwi_client")
@dataclass
class LeKiwiClientConfig(RobotConfig):
    # Network Configuration
    remote_ip: str
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556

    # Must match the robot_model used on the host side so that _state_ft keys are consistent.
    # alohamini1   – so-arm-5dof (6 joints per arm, no wrist_yaw)
    # alohamini2   – am-arm-6dof (7 joints per arm, includes wrist_yaw)
    # alohamini2pro– am-arm-6dof (7 joints per arm, includes wrist_yaw)
    robot_model: str = "alohamini2"

    teleop_keys: dict[str, str] = field(
        default_factory=lambda: {
            # Movement
            "forward": "w",
            "backward": "s",
            "left": "z",
            "right": "x",
            "rotate_left": "a",
            "rotate_right": "d",
            # Speed control
            "speed_up": "r",
            "speed_down": "f",
            # Z axis
            "lift_up": "u",
            "lift_down": "j",
            # quit teleop
            "quit": "q",
        }
    )

    cameras: dict[str, CameraConfig] = field(default_factory=lekiwi_cameras_config)

    polling_timeout_ms: int = 15
    connect_timeout_s: int = 5
